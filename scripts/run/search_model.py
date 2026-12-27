from core.models import DHSearcher
import torch
from copy import deepcopy
from core.args_search import get_args
from core.data import load_data
from core.models.load_model import load_pre_post, load_lazy_hetero_weights
from core.models.DHSpaceSearch import DHNet, DHSpace, DHSearcher
from core.models.DHSpaceMeta import DHSpaceMeta
from core.trainer import load_trainer
from core.utils import setup_seed
import json
import os

if __name__ == "__main__":
    args = get_args()

    # dataset
    dataset, args = load_data(args)
    hid_dim, metadata, twin, KTO, KN, KR, n_heads, predict_type, device = (
        args.hid_dim,
        dataset.metadata,
        args.twin,
        args.KTO,
        args.KN,
        args.KR,
        args.n_heads,
        args.predict_type,
        args.device,
    )

    # model
    setup_seed(args.seed)
    featemb, nclf_linear = load_pre_post(args, dataset)
    Net = DHNet
    n_layers = 2  # reuse the searched first layer for efficiency
    dhspaces = []
    # Parse meta-paths if requested
    use_meta = int(getattr(args, 'use_meta_paths', 0)) == 1 or args.model == 'DHSpaceMeta'
    meta_paths = []
    mp_str = getattr(args, 'meta_paths', '')
    if use_meta and isinstance(mp_str, str) and mp_str.strip():
        for seg in mp_str.split(';'):
            hops = [h.strip() for h in seg.split('+') if h.strip()]
            if hops:
                meta_paths.append(hops)
    SpaceCls = DHSpaceMeta if use_meta else DHSpace
    for i in range(n_layers - 1):
        dhspaces.append(
            SpaceCls(
                hid_dim,
                metadata,
                twin,
                KTO,
                KN,
                KR,
                n_heads,
                causal_mask=args.causal_mask,
                last_mask=False,
                full_mask=True,
                rel_time_type=args.rel_time_type,
                time_patch_num=args.patch_num,
                norm=args.norm,
                hupdate=args.hupdate,
                meta_paths=meta_paths if use_meta else None,
            )
        )
    dhspaces.append(
        SpaceCls(
            hid_dim,
            metadata,
            twin,
            KTO,
            KN,
            KR,
            n_heads,
            causal_mask=args.causal_mask,
            last_mask=True,
            full_mask=True,
            rel_time_type="relative",
            time_patch_num=1,
            norm=args.norm,
            hupdate=args.hupdate,
            meta_paths=meta_paths if use_meta else None,
        )
    )
    model = Net(
        hid_dim,
        twin,
        metadata,
        dhspaces,
        predict_type,
        featemb=featemb,
        nclf_linear=nclf_linear,
        hlinear_act=args.hlinear_act,
    )
    load_lazy_hetero_weights(args, dataset, model)

    # device
    model = model.to(device)
    dataset.to(device)
    if args.resume:
        model.load_state_dict(
            torch.load(os.path.join(args.supernet_dir, f"checkpoint{args.resume}"))
        )

    # trainer
    trainer, criterion = load_trainer(args)
    searcher = DHSearcher(
        criterion, args.supernet_dir, None, n_warmup=args.n_warmup, args=args
    )
    best_pop = searcher.search(model, dhspaces, dataset, topk=args.topk)

    # logs
    info_dict = args.__dict__
    configs = []
    for i, (config, estimation) in enumerate(best_pop):
        arch_info_dict = deepcopy(info_dict)
        arch_dir = os.path.join(args.arch_dir, f"{i}")
        os.makedirs(arch_dir, exist_ok=True)
        fconfig = os.path.join(arch_dir, "config")
        torch.save(config, fconfig)
        json.dump(
            info_dict,
            open(os.path.join(arch_dir, "supernet.json"), "w"),
            indent=4,
            sort_keys=True,
        )
        open(os.path.join(arch_dir, "config_read.txt"), "w").write(f"{config}")
        configs.append(arch_dir)

    # rerun the searched model
    torch.cuda.empty_cache()
    dev = args.device.split(":")[-1]
    arch_dir = configs[0]
    results = []
    for seed in [11, 22, 33]:
        log_dir = f"{arch_dir}/{seed}"
        os.makedirs(log_dir, exist_ok=True)
        retrain_model = 'DHSpaceMeta' if use_meta else 'DHSpace'
        extra = ''
        if use_meta and mp_str.strip():
            extra = f' --meta_paths "{mp_str}"'
        
        # Propagate regression/task args
        for arg_name in ["task", "target_mode", "loss_mode", "patience", "max_epochs", "norm_target"]:
            val = getattr(args, arg_name, None)
            if val is not None:
                extra += f' --{arg_name} {val}'

        cmd = (
            f'python scripts/run/run_model.py --seed {seed} --device {dev} --model {retrain_model} '
            f'--twin {args.twin} --log_dir "{log_dir}" --dhconfig "{arch_dir}" --dataset {args.dataset} '
            f'--n_heads {args.n_heads} --norm {args.norm} --hlinear_act {args.hlinear_act} --lr {args.lr} --wd {args.wd}{extra} > "{log_dir}/log.txt"'
        )
        with open(os.path.join(log_dir, "cmd.sh"), "w") as f:
            f.write(cmd)
        os.system(cmd)
        # Be robust to task type: regression uses test_mae, classification uses test_auc
        metric = None
        info_path = os.path.join(log_dir, "info.json")
        if os.path.exists(info_path):
            try:
                info = json.load(open(info_path))
                # Prefer dataset-appropriate keys
                for k in ("test_mae", "test_auc", "test_acc", "macro_f1", "test_f1"):
                    if k in info and info[k] is not None:
                        metric = info[k]
                        break
            except Exception:
                metric = None
        if metric is None:
            # Best-effort: leave a placeholder but do not crash the whole job
            metric = float("nan")
        results.append(metric)
    with open(os.path.join(arch_dir, "results.txt"), "w") as f:
        f.write(str(results))
