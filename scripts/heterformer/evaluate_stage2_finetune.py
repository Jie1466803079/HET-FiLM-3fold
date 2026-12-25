"""Stage-2 fine-tune eval for Heterformer (3-fold uniform protocol).

This script is the fine-tuning counterpart of evaluate_stage2.py. The original
freezes the Stage-1 encoder and trains only an MLP head over cached node
embeddings; this one unfreezes the encoder and backprops the regression loss
through BERT + the Heterformer graph layers, so Stage 2 reshapes the encoder
the way the other 12 Table 5.2 models do.

Trade-offs vs the frozen version:
  * cannot cache embeddings — each training step re-encodes the batch's funds
    and stocks on the fly.
  * batch size at the edge level is 4 (vs 512 cached pairs in the frozen eval)
    because 2 nodes × 4 edges × (1 self + 5 book-neighbour) BERT forward+bwd
    passes already use ~20 GB on a V100 32 GB with fp16.
  * ~6-10× slower wall-clock than the frozen eval. Walltime budget 24 h.

CLI mirrors evaluate_stage2.py; three new flags:
  --encoder_lr        learning rate for BERT + Heterformer encoder (default 1e-5)
  --edge_batch_size   edges per optimizer step (default 4)
  --head_lr           head LR (default 1e-3, same as frozen eval's --head_lr)
  --grad_accum        accumulate N micro-batches before step (default 4)
  --no_fp16           disable fp16 autocast (default: fp16 on)
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

GRAPH_PKL = ("/srv/scratch/dbgcse/jieliu/mutual_fund_prediction/CRSP_code_v4/"
             "DHGAS/graphs/graphs_v2_portfolio_clean_with_ids_since_2005Q3.pkl")
TEXT_JSON = ("/srv/scratch/dbgcse/jieliu/mutual_fund_prediction/"
             "sec_filings_project/extracted/"
             "fund_485bpos_sections_temporal_v2_clean_report_anchored_carry.json")


def _encode_columns(tok, cols: List[str], max_length: int, n_book: int,
                    n_mta: int, device: str):
    text_cols = cols[: 1 + n_book]
    mta_cols = cols[1 + n_book :]
    assert len(mta_cols) == n_mta
    enc = tok(text_cols, max_length=max_length, padding="max_length",
              truncation=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention = enc["attention_mask"].to(device)
    mta_ids = torch.tensor([int(x) for x in mta_cols],
                           dtype=torch.long, device=device)
    text_mask = torch.tensor([1 if c.strip() else 0 for c in text_cols],
                             dtype=torch.long, device=device)
    mta_mask = (mta_ids != 0).long()
    node_mask = torch.cat([text_mask, mta_mask], dim=0)
    return input_ids, attention, mta_ids, node_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data_dir",
        default="/srv/scratch/dbgcse/jieliu/mutual_fund_prediction/"
                "sec_filings_project/heterformer_data/"
                "f1_narrow_q40train_q43-48val_q51-64test",
    )
    ap.add_argument("--ckpt_path", required=True)
    ap.add_argument("--pretrain_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--book_neighbour", type=int, default=5)
    ap.add_argument("--shelves_neighbour", type=int, default=5)
    ap.add_argument("--author_neighbour", type=int, default=0)
    ap.add_argument("--heter_embed_size", type=int, default=64)
    ap.add_argument("--head_hidden", type=int, default=256)
    ap.add_argument("--head_epochs", type=int, default=10)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--head_dropout", type=float, default=0.2)
    ap.add_argument("--encoder_lr", type=float, default=1e-5,
                    help="LR for BERT + Heterformer encoder (fine-tune).")
    ap.add_argument("--edge_batch_size", type=int, default=4,
                    help="Edges per micro-batch (optimizer step uses grad_accum "
                         "× edge_batch_size edges effectively).")
    ap.add_argument("--grad_accum", type=int, default=4,
                    help="Gradient accumulation steps.")
    ap.add_argument("--no_fp16", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    data_dir = Path(args.data_dir)
    ckpt_path = Path(args.ckpt_path)
    pretrain_dir = Path(args.pretrain_dir) if args.pretrain_dir \
        else data_dir / "pretrain_dir"
    out_dir = Path(args.out_dir) if args.out_dir \
        else ckpt_path.parent / "eval_stage2_finetune"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "meta.json") as f:
        meta = json.load(f)
    print(f"[stage2-ft] meta protocol={meta.get('protocol')}", flush=True)

    n_book = args.book_neighbour
    n_mta = args.shelves_neighbour + args.author_neighbour + 3

    # ── Load Stage-1 encoder (UNFROZEN) ───────────────────────────────────
    sys.path.insert(
        0,
        "/srv/scratch/dbgcse/jieliu/mutual_fund_prediction/mutual_fund_prediction/"
        "third_party/heterformer_src",
    )
    from transformers import BertConfig, BertTokenizerFast
    from src.model.HeterformerD import HeterFormerDsForNeighborPredict
    cfg = BertConfig.from_pretrained("bert-base-uncased", output_hidden_states=True)
    model = HeterFormerDsForNeighborPredict.from_pretrained(
        "bert-base-uncased", config=cfg)
    model.shelves_num = meta["shelves_num"]
    model.author_num = meta["author_num"]
    model.publisher_num = meta["publisher_num"]
    model.language_code_num = meta["language_code_num"]
    model.format_num = meta["format_num"]
    model.heter_embed_size = args.heter_embed_size
    model.book_neighbour = args.book_neighbour
    model.shelves_neighbour = args.shelves_neighbour
    model.author_neighbour = args.author_neighbour
    model.init_mta_embed(True, str(pretrain_dir))
    state = torch.load(str(ckpt_path), map_location="cpu")
    model.load_state_dict(state, strict=False)
    model.to(args.device).train()
    for p in model.parameters():
        p.requires_grad_(True)
    # BERT gradient checkpointing — frees activations memory at cost of recompute.
    # ~30% slower, ~2x memory headroom.
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            print(f"[stage2-ft] BERT gradient checkpointing: enabled")
        except Exception as e:
            print(f"[stage2-ft] gradient_checkpointing_enable failed: {e}")
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    hidden = model.config.hidden_size
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[stage2-ft] loaded encoder, hidden={hidden}, "
          f"trainable params={n_trainable:,}", flush=True)

    # ── q40 snapshot + text + neighbour context (same as frozen eval) ────
    print(f"[stage2-ft] loading graph...", flush=True)
    with open(GRAPH_PKL, "rb") as f:
        g = pickle.load(f)
    quarters = sorted(g.keys())
    train_snap = g[quarters[meta["train_quarter_idx"]]]
    train_date = meta["train_quarter_date"]
    fund_id_idx = train_snap["fund"].id_idx
    stock_id_idx = train_snap["stock"].id_idx
    n_funds_q40 = int(fund_id_idx.shape[0])
    n_stocks_q40 = int(stock_id_idx.shape[0])
    fund_gid_to_local = {int(fund_id_idx[i].item()): i for i in range(n_funds_q40)}
    stock_gid_to_local = {int(stock_id_idx[i].item()): i for i in range(n_stocks_q40)}

    print(f"[stage2-ft] loading text json...", flush=True)
    with open(TEXT_JSON) as f:
        text_records = json.load(f)
    fund_gid_to_text: Dict[int, str] = {}
    for r in text_records:
        if str(r.get("timestamp")) == train_date:
            fund_gid_to_text[int(r["id_idx"])] = (r.get("strategy") or "").strip()
    fund_texts: List[str] = []
    for i in range(n_funds_q40):
        gid = int(fund_id_idx[i].item())
        t = fund_gid_to_text.get(gid, "")[:meta.get("max_text_chars", 8192)]
        t = t.replace("\t", " ").replace("$$", " ").replace("\n", " ").replace("\r", " ")
        fund_texts.append(t)

    q40_fund_to_stocks: Dict[int, List[int]] = defaultdict(list)
    q40_stock_to_funds: Dict[int, List[int]] = defaultdict(list)
    e = train_snap[("fund", "holds_stock", "stock")].edge_index
    e_attr = train_snap[("fund", "holds_stock", "stock")].edge_attr
    train_edge_weight: Dict[Tuple[int, int], float] = {}
    for k in range(e.shape[1]):
        f, s = int(e[0, k].item()), int(e[1, k].item())
        q40_fund_to_stocks[f].append(s)
        q40_stock_to_funds[s].append(f)
        train_edge_weight[(f, s)] = float(e_attr[k].item())
    fund_to_mgmt: Dict[int, int] = {}
    if ("fund", "by_company", "mgmt_company") in train_snap.edge_types:
        em = train_snap[("fund", "by_company", "mgmt_company")].edge_index
        for k in range(em.shape[1]):
            fl, c = int(em[0, k].item()), int(em[1, k].item())
            fund_to_mgmt[fl] = c

    def pad_to_k(chosen, k):
        while len(chosen) < k:
            chosen.append(-1)
        return chosen[:k]
    def shift(x): return x + 1 if x >= 0 else 0

    def build_fund_cols(f_idx: int) -> List[str]:
        self_text = fund_texts[f_idx]
        co = set()
        for s in q40_fund_to_stocks.get(f_idx, []):
            for ff in q40_stock_to_funds.get(s, []):
                if ff != f_idx: co.add(ff)
        cand = list(co)
        if len(cand) < n_book:
            extra = [x for x in range(n_funds_q40) if x != f_idx and x not in co]
            extra.sort(); cand += extra[: (n_book - len(cand))]
        tn = pad_to_k(cand[:n_book], n_book)
        tn_text = [fund_texts[c] if c >= 0 and fund_texts[c] else "" for c in tn]
        sh = pad_to_k(list(q40_fund_to_stocks.get(f_idx, []))[: args.shelves_neighbour],
                      args.shelves_neighbour)
        pub = fund_to_mgmt.get(f_idx, -1)
        return ([self_text] + tn_text + [str(shift(x)) for x in sh]
                + [str(shift(pub)), "0", "0"])

    def build_stock_cols(s_idx: int) -> List[str]:
        funds = list(q40_stock_to_funds.get(s_idx, []))[: n_book]
        tn = pad_to_k(funds, n_book)
        tn_text = [fund_texts[c] if c >= 0 and fund_texts[c] else "" for c in tn]
        co = set()
        for f in q40_stock_to_funds.get(s_idx, []):
            for ss in q40_fund_to_stocks.get(f, []):
                if ss != s_idx: co.add(ss)
        cand = list(co)
        if len(cand) < args.shelves_neighbour:
            extra = [x for x in range(n_stocks_q40) if x != s_idx and x not in co]
            extra.sort(); cand += extra[: (args.shelves_neighbour - len(cand))]
        sh = pad_to_k(cand[: args.shelves_neighbour], args.shelves_neighbour)
        return ([""] + tn_text + [str(shift(x)) for x in sh] + ["0", "0", "0"])

    def encode(cols: List[str], no_grad: bool = False) -> torch.Tensor:
        """Differentiable node encoding (unless no_grad=True)."""
        ids, attn, mta, mask = _encode_columns(
            tok, cols, args.max_length, n_book, n_mta, args.device)
        ctx = torch.no_grad() if no_grad else torch.enable_grad()
        with ctx:
            emb = model.infer(ids.unsqueeze(0), attn.unsqueeze(0),
                              mta.unsqueeze(0), mask.unsqueeze(0))
        return emb.squeeze(0).float()  # keep on device, keep grad

    # ── Edge rows: train / val / test ─────────────────────────────────────
    train_rows: List[Tuple[int, int, float]] = \
        [(f, s, w) for (f, s), w in train_edge_weight.items()]
    print(f"[stage2-ft] train (q40) edges: {len(train_rows)}", flush=True)

    def read_eval_sidecar(path: Path):
        rows = []
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                rows.append((int(r["fund_local"]), int(r["stock_local"]),
                             int(r["quarter_idx"]), r["quarter_date"]))
        return rows
    val_rows = read_eval_sidecar(data_dir / "val_index.jsonl")
    test_rows = read_eval_sidecar(data_dir / "test_index.jsonl")
    print(f"[stage2-ft] val/test sidecar rows: {len(val_rows)} / {len(test_rows)}", flush=True)

    # Resolve val/test weights
    by_quarter: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for f, s, qi, _ in val_rows + test_rows:
        by_quarter[qi].append((f, s))
    weight_lookup: Dict[Tuple[int, int, int], float] = {}
    etype = ("fund", "holds_stock", "stock")
    for qi, _pairs in by_quarter.items():
        snap = g[quarters[qi]]
        if etype not in snap.edge_types: continue
        e_i = snap[etype].edge_index
        e_w = snap[etype].edge_attr
        fg = snap["fund"].id_idx
        sg = snap["stock"].id_idx
        pair_w: Dict[Tuple[int, int], float] = {}
        for k in range(e_i.shape[1]):
            fl_t = int(e_i[0, k].item()); sl_t = int(e_i[1, k].item())
            if fl_t < fg.shape[0] and sl_t < sg.shape[0]:
                pair_w[(int(fg[fl_t].item()), int(sg[sl_t].item()))] = float(e_w[k].item())
        gid_inv_f = {v: k for k, v in fund_gid_to_local.items()}
        gid_inv_s = {v: k for k, v in stock_gid_to_local.items()}
        for f_loc, s_loc in _pairs:
            f_gid = gid_inv_f.get(f_loc); s_gid = gid_inv_s.get(s_loc)
            if f_gid is None or s_gid is None: continue
            w = pair_w.get((f_gid, s_gid))
            if w is not None:
                weight_lookup[(f_loc, s_loc, qi)] = w

    # Filter val/test to those with resolvable weights + endpoints known in q40
    val_edges = [(f, s, weight_lookup[(f, s, qi)], qi, qd)
                 for f, s, qi, qd in val_rows if (f, s, qi) in weight_lookup]
    test_edges = [(f, s, weight_lookup[(f, s, qi)], qi, qd)
                  for f, s, qi, qd in test_rows if (f, s, qi) in weight_lookup]
    print(f"[stage2-ft] val/test with weights: {len(val_edges)} / {len(test_edges)}", flush=True)

    # ── Head module ───────────────────────────────────────────────────────
    class Head(nn.Module):
        def __init__(self, d_in, d_hid, p):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, d_hid), nn.GELU(), nn.Dropout(p),
                nn.Linear(d_hid, d_hid), nn.GELU(), nn.Dropout(p),
                nn.Linear(d_hid, 1),
            )
        def forward(self, x): return self.net(x).squeeze(-1)
    head = Head(2 * hidden, args.head_hidden, args.head_dropout).to(args.device)

    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.requires_grad],
             "lr": args.encoder_lr, "weight_decay": 1e-3},
            {"params": head.parameters(),
             "lr": args.head_lr, "weight_decay": 1e-3},
        ],
    )
    use_fp16 = (not args.no_fp16) and args.device.startswith("cuda")
    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None
    print(f"[stage2-ft] optimizer: encoder_lr={args.encoder_lr} head_lr={args.head_lr} "
          f"edge_batch_size={args.edge_batch_size} grad_accum={args.grad_accum} "
          f"fp16={use_fp16}", flush=True)

    # ── Training loop (edge-level mini-batching) ──────────────────────────
    train_edges_tensor = train_rows  # list of (f, s, w)
    n_tr = len(train_edges_tensor)

    def encode_edge_batch(batch_edges):
        """For a list of (f, s, w) tuples, encode both endpoints and return
        (X, Y) tensors on-device, differentiable."""
        xs = []
        ys = []
        for f, s, w in batch_edges:
            if f >= n_funds_q40 or s >= n_stocks_q40: continue
            h_f = encode(build_fund_cols(f))
            h_s = encode(build_stock_cols(s))
            xs.append(torch.cat([h_f, h_s]))
            ys.append(w)
        if not xs:
            return None, None
        return torch.stack(xs), torch.tensor(ys, dtype=torch.float32, device=args.device)

    @torch.no_grad()
    def eval_edges(edges):
        model.eval(); head.eval()
        preds, trues = [], []
        quarter_idx, quarter_date = [], []
        # Eval in micro-batches to control memory
        bs = max(args.edge_batch_size, 2)
        for i in range(0, len(edges), bs):
            chunk = edges[i:i + bs]
            xs = []
            for f, s, w, qi, qd in chunk:
                if f >= n_funds_q40 or s >= n_stocks_q40: continue
                h_f = encode(build_fund_cols(f), no_grad=True)
                h_s = encode(build_stock_cols(s), no_grad=True)
                xs.append(torch.cat([h_f, h_s]))
                trues.append(w); quarter_idx.append(qi); quarter_date.append(qd)
            if not xs: continue
            X = torch.stack(xs)
            yh = head(X).cpu().numpy().tolist()
            preds.extend(yh)
        model.train(); head.train()
        return (np.asarray(preds, dtype=np.float32),
                np.asarray(trues, dtype=np.float32),
                quarter_idx, quarter_date)

    def compute_metrics(yh: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        mae = float(np.abs(yh - y).mean())
        rmse = float(np.sqrt(((yh - y) ** 2).mean()))
        ss_res = float(((y - yh) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
        return {"mae": mae, "rmse": rmse, "r2": r2, "n": int(len(y))}

    best_val_mse = float("inf")
    best_state = None
    for epoch in range(args.head_epochs):
        model.train(); head.train()
        perm = list(range(n_tr))
        random.shuffle(perm)
        running = 0.0; running_n = 0
        opt.zero_grad()
        step_in_accum = 0
        for i in range(0, n_tr, args.edge_batch_size):
            batch = [train_edges_tensor[j] for j in perm[i:i + args.edge_batch_size]]
            if use_fp16:
                with torch.cuda.amp.autocast():
                    X, Y = encode_edge_batch(batch)
                    if X is None: continue
                    yh = head(X)
                    loss = ((yh - Y) ** 2).mean() / args.grad_accum
                scaler.scale(loss).backward()
            else:
                X, Y = encode_edge_batch(batch)
                if X is None: continue
                yh = head(X)
                loss = ((yh - Y) ** 2).mean() / args.grad_accum
                loss.backward()
            running += loss.item() * args.grad_accum * X.size(0)
            running_n += X.size(0)
            step_in_accum += 1
            if step_in_accum >= args.grad_accum:
                if use_fp16:
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                opt.zero_grad()
                step_in_accum = 0
        if step_in_accum > 0:
            if use_fp16: scaler.step(opt); scaler.update()
            else: opt.step()
            opt.zero_grad()
        tr_mse = running / max(1, running_n)
        v_pred, v_true, _, _ = eval_edges(val_edges)
        v_mse = float(((v_pred - v_true) ** 2).mean()) if len(v_true) else float("inf")
        v_mae = float(np.abs(v_pred - v_true).mean()) if len(v_true) else float("inf")
        print(f"  epoch {epoch}: train_mse={tr_mse:.6f} val_mae={v_mae:.6f} "
              f"val_mse={v_mse:.6f}", flush=True)
        if v_mse < best_val_mse:
            best_val_mse = v_mse
            best_state = {
                "head": {k: v.detach().clone() for k, v in head.state_dict().items()},
                "encoder": {k: v.detach().clone() for k, v in model.state_dict().items()},
            }

    if best_state is not None:
        head.load_state_dict(best_state["head"])
        model.load_state_dict(best_state["encoder"], strict=False)

    # ── Final eval ────────────────────────────────────────────────────────
    v_pred, v_true, _, _ = eval_edges(val_edges)
    val_m = compute_metrics(v_pred, v_true) if len(v_true) else {"mae": 0.0, "rmse": 0.0, "r2": float("nan"), "n": 0}
    t_pred, t_true, qi_list, qd_list = eval_edges(test_edges)
    test_m = compute_metrics(t_pred, t_true) if len(t_true) else {"mae": 0.0, "rmse": 0.0, "r2": float("nan"), "n": 0}

    # Per-quarter test metrics
    by_q: Dict[int, List[int]] = defaultdict(list)
    for k, qi in enumerate(qi_list):
        by_q[qi].append(k)
    per_q = []
    for qi in sorted(by_q.keys()):
        idx = np.asarray(by_q[qi], dtype=np.int64)
        m = compute_metrics(t_pred[idx], t_true[idx])
        m["quarter_idx"] = qi
        m["quarter_date"] = qd_list[by_q[qi][0]]
        per_q.append(m)
        print(f"  q{qi} ({m['quarter_date']}): n={m['n']} MAE={m['mae']:.6f} "
              f"RMSE={m['rmse']:.6f} R2={m['r2']:.4f}", flush=True)

    out = {
        "val": val_m, "test": test_m,
        "best_val_mse": best_val_mse,
        "head_epochs": args.head_epochs,
        "head_lr": args.head_lr,
        "encoder_lr": args.encoder_lr,
        "edge_batch_size": args.edge_batch_size,
        "grad_accum": args.grad_accum,
        "head_hidden": args.head_hidden,
        "head_dropout": args.head_dropout,
        "fp16": use_fp16,
        "unfroze_encoder": True,
    }
    with open(out_dir / "overall_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    with open(out_dir / "per_quarter_metrics.json", "w") as f:
        json.dump(per_q, f, indent=2)
    torch.save(head.state_dict(), out_dir / "stage2_head.pt")
    torch.save(model.state_dict(), out_dir / "stage2_encoder.pt")
    print(f"[stage2-ft] val: MAE={val_m['mae']:.6f} RMSE={val_m['rmse']:.6f} "
          f"R2={val_m['r2']:.4f} (n={val_m['n']})", flush=True)
    print(f"[stage2-ft] test: MAE={test_m['mae']:.6f} RMSE={test_m['rmse']:.6f} "
          f"R2={test_m['r2']:.4f} (n={test_m['n']})", flush=True)
    print(f"[stage2-ft] wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
