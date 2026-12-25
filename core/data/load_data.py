from .crossdomain import CrossDomainUniDataset
from .ecomm import EcommUniDataset
from .yelp import YelpNCLFDataset
from .funds import FundsUniDataset


def load_data(args):
    model, shuffle, test_full, is_dynamic = (
        args.model,
        args.shuffle,
        args.test_full,
        args.dynamic,
    )

    def _resolve_time_window(default_tw: int) -> int:
        """Prefer explicit --time_window when --twin is unset; fall back to default for static models."""
        tw = args.twin
        if tw == -1 and getattr(args, "time_window", -1) != -1:
            tw = args.time_window
        if tw == -1 or not args.dynamic:
            tw = default_tw
        args.twin = tw
        return tw

    if args.dataset == "Aminer":
        time_window = _resolve_time_window(13)  # static models use full training data
        dataset = CrossDomainUniDataset(
            time_window=time_window,
            shuffle=shuffle,
            test_full=test_full,
            is_dynamic=is_dynamic,
        )
        args.in_dim, args.hid_dim, args.out_dim = (
            -1 if not args.homo else 32,
            8,
            8,
        )  # -1 refers to lazy parameterization for hetero models
        args.predict_type = "author"

    elif args.dataset == "Ecomm":
        time_window = _resolve_time_window(7)  # static models use full training data
        dataset = EcommUniDataset(
            time_window=time_window,
            shuffle=shuffle,
            test_full=test_full,
            is_dynamic=is_dynamic,
        )
        args.in_dim, args.hid_dim, args.out_dim = (
            -1 if not args.homo else 8,
            8,
            8,
        )  # -1 refers to lazy parameterization for hetero models
        args.predict_type = ["user", "item"]

    elif args.dataset == "Yelp-nc":
        time_window = _resolve_time_window(12)  # static models use full training data
        dataset = YelpNCLFDataset(
            time_window=time_window,
            shuffle=shuffle,
            test_full=test_full,
            is_dynamic=is_dynamic,
            val_ratio=0.1,
            test_ratio=0.1,
        )
        args.in_dim, args.hid_dim, args.out_dim = (
            -1 if not args.homo else 32,
            8,
            8,
        )  # -1 refers to lazy parameterization for hetero models
        args.num_classes = 3
        args.predict_type = "item"

    elif args.dataset == "Funds":
        time_window = _resolve_time_window(3)  # static models use full training data
        task = getattr(args, "task", "regression")
        dataset = FundsUniDataset(
            time_window=time_window,
            shuffle=shuffle,
            test_full=test_full,
            is_dynamic=is_dynamic,
            task=task,
        )
        # Respect CLI-provided dims where set; otherwise use sensible defaults.
        # - For hetero models, keep in_dim lazy (-1); for homo, default to 16 if unset.
        args.in_dim = -1 if not args.homo else (args.in_dim if args.in_dim != -1 else 16)
        if args.hid_dim == -1:
            args.hid_dim = 16
        if args.out_dim == -1:
            args.out_dim = 16
        # For link prediction task, need embeddings for both fund and stock
        if task == "link":
            args.predict_type = ["fund", "stock"]
        else:
            args.predict_type = "fund"
    else:
        raise NotImplementedError(f"Unknown dataset {args.dataset}")
    return dataset, args
