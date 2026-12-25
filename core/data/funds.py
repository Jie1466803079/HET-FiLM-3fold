from core.data.utils import time_select_edge_time as time_select
import torch_geometric.transforms as T
from core.utils import move_to, setup_seed
import random
import numpy as np
from core.data.utils import *
from torch_geometric.data import HeteroData, Data
import torch as th
import torch
from torch import Tensor, LongTensor, FloatTensor
from torch_geometric.transforms import ToUndirected
from core.data.utils import time_merge_edge_time
from core import config
import os.path as osp
import os
import pickle
import sys
import types
import dgl

# Create mock modules for missing torch_geometric components
def create_mock_module(name):
    mock = types.ModuleType(name)
    # Create mock classes for all the missing attributes
    mock_classes = ['GraphStore', 'FeatureStore', 'EdgeAttr', 'NodeAttr', 'TensorAttr']
    for cls_name in mock_classes:
        mock.__dict__[cls_name] = type(cls_name, (), {})
    return mock

# Mock the missing modules before loading pickle
if 'torch_geometric.data.graph_store' not in sys.modules:
    sys.modules['torch_geometric.data.graph_store'] = create_mock_module('torch_geometric.data.graph_store')
if 'torch_geometric.data.feature_store' not in sys.modules:
    sys.modules['torch_geometric.data.feature_store'] = create_mock_module('torch_geometric.data.feature_store')

dataroot = osp.join(config.dataroot, "funds")
# Allow overriding the graphs pickle path via environment variable FUNDS_GRAPH_PKL
# Allow overriding the graphs pickle path via environment variable FUNDS_GRAPH_PKL
datafile = os.environ.get(
    "FUNDS_GRAPH_PKL",
    "data/graph_data.pkl",
)

# Allow excluding manager nodes/edges via environment variable (default: include)
def _include_manager() -> bool:
    val = os.environ.get("INCLUDE_MANAGER", "1").strip().lower()
    return val in ("1", "true", "yes", "y")


class FundsDataset:
    def __init__(self, undirected=True):
        # Load the temporal graphs
        with open(datafile, 'rb') as f:
            self.graphs = pickle.load(f)

        if len(self.graphs) == 0:
            raise ValueError(f"No snapshots found in {datafile}")
        
        # Get the first graph as the base dataset
        first_timestamp = list(self.graphs.keys())[0]
        base_graph = self.graphs[first_timestamp]

        # Create a new HeteroData with time information
        self.dataset = HeteroData()
        
        # Define node types to keep (drop other_asset and manager by request)
        keep_node_types = {'fund', 'stock'}

        # Copy node features and all node attributes (only for selected node types)
        for ntype in base_graph.node_types:
            if ntype in keep_node_types:
                # If present_mask exists, drop inactive nodes to keep graphs compact
                pmask = base_graph[ntype].get('present_mask', None)
                if pmask is not None:
                    active_idx = torch.nonzero(pmask, as_tuple=False).view(-1)
                    self.dataset[ntype].x = base_graph[ntype].x[active_idx] if base_graph[ntype].x is not None else None
                    for key in base_graph[ntype].keys():
                        if key in ['x', 'num_nodes']:
                            continue
                        val = base_graph[ntype][key]
                        if isinstance(val, torch.Tensor) and val.size(0) == pmask.size(0):
                            self.dataset[ntype][key] = val[active_idx]
                        else:
                            self.dataset[ntype][key] = val
                    self.dataset[ntype].num_nodes = active_idx.numel()
                    # store a filtered present_mask
                    self.dataset[ntype].present_mask = torch.ones(active_idx.numel(), dtype=torch.bool)
                else:
                    self.dataset[ntype].x = base_graph[ntype].x
                    for key in base_graph[ntype].keys():
                        if key not in ['x', 'num_nodes']:
                            self.dataset[ntype][key] = base_graph[ntype][key]
                    if "num_nodes" in base_graph[ntype].keys():
                        self.dataset[ntype].num_nodes = base_graph[ntype].num_nodes
        
        # Define edges to keep (only fund-stock relations)
        keep_edge_types = {
            ('fund', 'holds_stock', 'stock'),
            ('stock', 'rev_holds_stock', 'fund'),
        }
        
        # Copy edges and add time information (only for selected edge types)
        for etype in base_graph.edge_types:
            if etype in keep_edge_types:
                ei = base_graph[etype].edge_index
                # Filter edges to active nodes if present_mask exists
                src_type, _, dst_type = etype
                src_nodes = self.dataset[src_type].num_nodes
                dst_nodes = self.dataset[dst_type].num_nodes
                src_mask = self.dataset[src_type].get('present_mask', torch.ones(src_nodes, dtype=torch.bool))
                dst_mask = self.dataset[dst_type].get('present_mask', torch.ones(dst_nodes, dtype=torch.bool))
                keep = src_mask[ei[0]] & dst_mask[ei[1]]
                self.dataset[etype].edge_index = ei[:, keep]
                # Copy edge attributes and fix non-positive weights for fund-stock edges
                if hasattr(base_graph[etype], "edge_attr"):
                    edge_attr = base_graph[etype].edge_attr[keep]
                    if etype == ("fund", "holds_stock", "stock"):
                        if edge_attr.numel() > 0:
                            mean_val = edge_attr.mean()
                            mask = edge_attr <= 0
                            if mask.any():
                                edge_attr = edge_attr.clone()
                                edge_attr[mask] = mean_val
                    self.dataset[etype].edge_attr = edge_attr
                # Add time information if available
                if hasattr(base_graph[etype], 'edge_time'):
                    self.dataset[etype].edge_time = base_graph[etype].edge_time[keep]
                else:
                    # Create default edge time if not available
                    num_edges = self.dataset[etype].edge_index.shape[1]
                    self.dataset[etype].edge_time = th.zeros(num_edges, dtype=th.long)
        
        self.metadata = self.dataset.metadata()
        # Determine target scale for bookkeeping
        try:
            fund_attrs = base_graph['fund']
            if 'y_normalized' in fund_attrs.keys():
                # If y equals y_normalized, we mark as normalized; otherwise raw
                y_eq_norm = th.allclose(fund_attrs.y, fund_attrs.y_normalized)
                self.target_scale = 'normalized' if y_eq_norm else 'raw'
            else:
                self.target_scale = 'raw'
        except Exception:
            self.target_scale = 'unknown'

    def times(self):
        return list(range(len(self.graphs)))


def _to_percentile_rank(y: torch.Tensor) -> torch.Tensor:
    """Convert a 1D tensor to percentile ranks in [0,1]. Ties handled by average rank.

    This is robust for noisy targets and aligns with IC/Rank-IC optimization.
    """
    if y.dim() != 1:
        y = y.view(-1)
    # argsort twice to get ranks [0..n-1]; handle ties by averaging positions
    sorted_vals, sorted_idx = torch.sort(y)
    ranks = torch.empty_like(sorted_idx, dtype=torch.float)
    ranks[sorted_idx] = torch.arange(len(y), dtype=torch.float)
    # Normalize to [0,1]
    return ranks / max(len(y) - 1, 1)


def get_eval_data(data):
    """Extract fund nodes for evaluation."""
    # Create simple Data object like Yelp node classification
    eval_data = Data()
    X = data["fund"].x
    mask = data["fund"].present_mask if "present_mask" in data["fund"].keys() else None
    # Optionally keep the first 3 scalar features for tabular baselines.
    # Default behavior: mask them to emphasize relational/temporal signal.
    keep_scalars = os.environ.get("KEEP_FUND_SCALARS", "0").strip().lower() in ("1","true","yes","y")
    try:
        if X.dim() == 2 and X.size(1) >= 3:
                X = X.clone()
                if not keep_scalars:
                    # Drop fund_age_w, exp_ratio_w, tna_latest_w by zeroing columns 0,1,2
                    X[:, 0:3] = 0
    except Exception:
        pass
    eval_data.x = X  # Fund features (masked)
    if mask is not None:
        eval_data.present_mask = mask

    # Choose target based on mode and desired value scale
    target_mode = os.environ.get("TARGET_MODE", "value").lower()
    target_value_scale = os.environ.get("TARGET_VALUE_SCALE", "normalized").lower()

    # Default: use stored y
    y = data["fund"].y if "y" in data["fund"].keys() else None

    if target_mode == "rank":
        # Rank over available target (prefer normalized if present)
        if "y_normalized" in data["fund"].keys():
            y_rank = data["fund"].y_normalized
        elif y is not None:
            y_rank = y
        else:
            y_rank = data["fund"].y_raw if "y_raw" in data["fund"].keys() else None
        try:
            eval_data.y = _to_percentile_rank(y_rank)
        except Exception:
            eval_data.y = y_rank
    else:
        # value mode: select raw vs normalized explicitly
        if target_value_scale == "raw" and "y_raw" in data["fund"].keys():
            eval_data.y = data["fund"].y_raw
        elif target_value_scale == "normalized" and "y_normalized" in data["fund"].keys():
            eval_data.y = data["fund"].y_normalized
        else:
            # fallback to whatever is stored in y
            eval_data.y = y
    # Apply present_mask if available to drop padded nodes
    if mask is not None and hasattr(eval_data, "y") and isinstance(eval_data.y, torch.Tensor):
        m = mask.bool()
        eval_data.y = eval_data.y[m]
        if hasattr(eval_data, "x") and isinstance(eval_data.x, torch.Tensor) and eval_data.x.size(0) == mask.numel():
            eval_data.x = eval_data.x[m]
    return eval_data


class FundsUniDataset:
    def __init__(
        self, time_window=1, shuffle=True, test_full=False, is_dynamic=True, seed=22, task="regression"
    ):
        self.time_window = time_window
        self.shuffle = shuffle
        self.is_dynamic = is_dynamic
        self.task = task
        # If link task, enable negative resample per epoch if desired
        self.resample_train_neg = True if task == "link" else False

        setup_seed(seed)  # seed preprocess
        dataset = FundsDataset(undirected=True)

        setup_seed(seed)  # seed spliting
        times = dataset.times()  # [0, 1, 2, ..., len(graphs)-1]

        # Get the actual temporal graphs
        temporal_graphs = dataset.graphs
        sorted_timestamps = sorted(temporal_graphs.keys())

        # Create time-based snapshots using actual temporal data
        # First, create a unified node set across all time steps (use global IDs when available)
        unified_node_sets = {}
        # Only keep fund and stock nodes (drop other_asset/manager)
        base_node_types = ['fund', 'stock']
        for ntype in base_node_types:
            all_node_ids = set()
            for timestamp in sorted_timestamps:
                graph = temporal_graphs[timestamp]
                if ntype in graph.node_types:
                    # Prefer global IDs if present (e.g., fund.id_idx), else fallback to local indices
                    try:
                        if 'id_idx' in graph[ntype].keys():
                            node_ids = set(graph[ntype]['id_idx'].tolist())
                        else:
                            node_ids = set(range(graph[ntype].num_nodes))
                    except Exception:
                        node_ids = set(range(graph[ntype].num_nodes))
                    all_node_ids.update(node_ids)
            unified_node_sets[ntype] = sorted(list(all_node_ids))

        # If a requested type has no nodes in the pickle (e.g., manager removed),
        # keep a single placeholder id so learnable embeddings have a vocabulary.
        for ntype in base_node_types:
            if len(unified_node_sets.get(ntype, [])) == 0:
                unified_node_sets[ntype] = [0]

        # Create snapshots with unified node sets - similar to ecomm datas
        datas = [FundsUniDataset._time_select_funds_unified(temporal_graphs[sorted_timestamps[i]], i, unified_node_sets) for i in times]  # heteros
        self.dataset = dataset.dataset
        self.metadata = dataset.metadata
        # Propagate target scale indicator
        self.target_scale = getattr(dataset, 'target_scale', 'unknown')
        maxt = len(times)
        print(f"time length :  {maxt}")

        # Proper temporal split with no information leakage
        # Split timestamps into non-overlapping periods with gaps

        # Adaptive temporal split to ensure sufficient val/test even with large time_window
        # Reserve at least 10% for val and 10% for test (with minimum counts)
        min_val_pct = 0.10
        min_test_pct = 0.10
        min_val_len = max(2, int(maxt * min_val_pct))
        min_test_len = max(3, int(maxt * min_test_pct))

        # Start from the end to guarantee test size, then back-fill val and train with gaps
        test_end = maxt - 1
        gap1 = time_window
        gap2 = time_window

        # Adjust gaps if the total overhead is too large for the dataset length
        total_overhead = gap1 + gap2 + min_val_len + min_test_len
        if total_overhead + time_window > maxt:
            # Reduce gaps to fit, keeping at least gap=1
            room = max(0, maxt - (min_val_len + min_test_len) - time_window)
            new_gap = max(1, room // 2)
            print(f"⚠️  time_window={time_window} is large for T={maxt}. Reducing gaps: {gap1},{gap2} -> {new_gap}")
            gap1 = gap2 = new_gap

        # Compute splits backwards
        test_start = max(time_window, test_end - min_test_len + 1)
        val_end = test_start - gap2 - 1
        val_start = max(time_window, val_end - min_val_len + 1)
        train_end = val_start - gap1 - 1

        # If train segment is invalid, relax gaps further and/or shrink val to keep ordering
        if train_end < time_window:
            # First, try reducing gaps to 1
            if gap1 > 1 or gap2 > 1:
                gap1 = max(1, gap1 // 2)
                gap2 = max(1, gap2 // 2)
                val_end = test_start - gap2 - 1
                val_start = max(time_window, val_end - min_val_len + 1)
                train_end = val_start - gap1 - 1

            # If still invalid, shrink val length but keep at least 1
            if train_end < time_window:
                val_start = max(time_window, val_start - (time_window - train_end))
                train_end = val_start - gap1 - 1

            # Final guard: if still invalid, clamp train_end
            if train_end < time_window:
                train_end = time_window

        # Final sanity to maintain ordering and non-negative gaps
        val_start = max(val_start, train_end + gap1 + 1)
        val_end = max(val_end, val_start)
        test_start = max(test_start, val_end + gap2 + 1)
        test_end = maxt - 1

        print(f"Temporal splits with gaps:")
        print(f"Train period: 0 -> {train_end} (predict {time_window} -> {train_end})")
        print(f"Gap 1: {train_end+1} -> {val_start-1}")
        print(f"Val period: {val_start} -> {val_end} (predict {val_start} -> {val_end})")
        print(f"Gap 2: {val_end+1} -> {test_start-1}")
        print(f"Test period: {test_start} -> {test_end} (predict {test_start} -> {test_end})")

        self.train_target_range = (time_window, train_end)
        self.val_target_range = (val_start, val_end)
        self.test_target_range = (test_start, test_end)
        self.gap1 = gap1
        self.gap2 = gap2
        self.time_window = time_window

        # Optional: pre-transform specific scalar features before scaling (e.g., log(TNA)).
        def _log_tna_enabled() -> bool:
            # Default OFF unless explicitly enabled via env
            return os.environ.get("LOG_TNA", "0").strip().lower() in ("1","true","yes","y")

        if _log_tna_enabled():
            # Apply log(1+TNA) to the 3rd fund column (index 2) if present.
            for d in datas:
                try:
                    if "fund" in d.node_types and hasattr(d["fund"], 'x') and d["fund"].x is not None:
                        x = d["fund"].x
                        if x.dim() == 2 and x.size(1) >= 3:
                            eps = float(os.environ.get("LOG_TNA_EPS", "1e-9"))
                            x[:, 2] = torch.log1p(torch.clamp(x[:, 2], min=0.0) + eps)
                            d["fund"].x = x
                except Exception:
                    pass

        # Optional split-safe rescaling to avoid any global-scaling leakage from source graphs
        def _use_split_safe_scaling() -> bool:
            val = os.environ.get("SPLIT_SAFE_FEATURE_SCALING", "1").strip().lower()
            return val in ("1", "true", "yes", "y")

        def _scaling_method() -> str:
            # Default to train-only automatic policy
            return os.environ.get("FEATURE_SCALING_METHOD", "auto").strip().lower()

        def _apply_winsorization() -> bool:
            val = os.environ.get("APPLY_WINSORIZATION", "0").strip().lower()
            return val in ("1", "true", "yes", "y")

        def _winsorization_limits() -> tuple:
            pct_low = float(os.environ.get("WINSORIZE_PCT_LOW", "1.0"))
            pct_high = float(os.environ.get("WINSORIZE_PCT_HIGH", "99.0"))
            return pct_low, pct_high

        if _use_split_safe_scaling():
            # Determine training indices
            train_indices = list(range(time_window, train_end + 1))

            # Collect training features for both fund and stock nodes
            fund_train_list = []
            stock_train_list = []

            for k in train_indices:
                # Fund features
                if "fund" in datas[k].node_types:
                    xk = datas[k]["fund"].x
                    mask = datas[k]["fund"].present_mask if "present_mask" in datas[k]["fund"].keys() else torch.ones(xk.size(0), dtype=torch.bool)
                    if xk.dim() == 2 and xk.size(0) > 0:
                        fund_train_list.append(xk[mask])

                # Stock features
                if "stock" in datas[k].node_types:
                    xk = datas[k]["stock"].x
                    mask = datas[k]["stock"].present_mask if "present_mask" in datas[k]["stock"].keys() else torch.ones(xk.size(0), dtype=torch.bool)
                    if xk.dim() == 2 and xk.size(0) > 0:
                        stock_train_list.append(xk[mask])

            scaling_method = _scaling_method()

            # Helper: compute auto per-feature policy and scaling stats
            def compute_auto_stats(train_tensor: torch.Tensor):
                if train_tensor is None or train_tensor.numel() == 0:
                    return None
                X = train_tensor
                num_cols = X.size(1)
                # Thresholds (configurable via env)
                kurt_wins = float(os.environ.get("AUTO_KURT_WINS", "5.0"))
                outlier_wins = float(os.environ.get("AUTO_OUTLIER_WINS", "0.10"))
                kurt_robust_min = float(os.environ.get("AUTO_KURT_ROBUST_MIN", "1.0"))
                skew_robust = float(os.environ.get("AUTO_SKEW_ROBUST", "0.5"))
                pct_low, pct_high = _winsorization_limits()

                wins_flags = torch.zeros(num_cols, dtype=torch.bool)
                robust_flags = torch.zeros(num_cols, dtype=torch.bool)
                q_low = torch.zeros(num_cols)
                q_high = torch.zeros(num_cols)

                # Compute per-column stats and decide policy
                for j in range(num_cols):
                    v = X[:, j]
                    # Basic quantiles
                    q1 = torch.quantile(v, 0.25)
                    q3 = torch.quantile(v, 0.75)
                    iqr = torch.clamp(q3 - q1, min=1e-12)
                    lo = q1 - 1.5 * iqr
                    hi = q3 + 1.5 * iqr
                    out_rate = ((v < lo) | (v > hi)).float().mean().item()
                    # Moments for skew/kurt (population-style)
                    mu = v.mean()
                    sd = torch.clamp(v.std(unbiased=False), min=1e-12)
                    z = (v - mu) / sd
                    skew = z.pow(3).mean().item()
                    kurt_excess = z.pow(4).mean().item() - 3.0

                    # Winsorize only when BOTH kurtosis and outlier rate are high
                    if (kurt_excess >= kurt_wins) and (out_rate >= outlier_wins):
                        wins_flags[j] = True
                        robust_flags[j] = True  # robust scaling after winsorization
                    elif (kurt_excess >= kurt_robust_min) or (abs(skew) >= skew_robust):
                        robust_flags[j] = True

                    # Pre-compute winsorization thresholds regardless; used if wins_flags[j]
                    q_low[j] = torch.quantile(v, pct_low / 100.0)
                    q_high[j] = torch.quantile(v, pct_high / 100.0)

                # Apply winsorization to training copy for scale estimation
                Xw = X.clone()
                for j in range(num_cols):
                    if wins_flags[j]:
                        Xw[:, j] = torch.clamp(Xw[:, j], min=q_low[j], max=q_high[j])

                # Pass 2: always z-score on (winsorized) training data
                centers = Xw.mean(dim=0)
                scales = Xw.std(dim=0, unbiased=False).clamp(min=1e-8)

                return dict(wins_flags=wins_flags, robust_flags=robust_flags, q_low=q_low, q_high=q_high, centers=centers, scales=scales)

            # Apply scaling according to selected method
            if len(fund_train_list) > 0:
                fund_train_all = torch.cat(fund_train_list, dim=0)

                if scaling_method == "auto":
                    stats = compute_auto_stats(fund_train_all)
                    if stats is not None:
                        # Log scaling info
                        nc = fund_train_all.size(1)
                        col_info = []
                        for j in range(nc):
                            tag = ""
                            if stats["wins_flags"][j]:
                                tag = "wins+zscore"
                            else:
                                tag = "zscore"
                            col_info.append(f"col{j}:{tag}")
                        print(f"[FEAT SCALE] fund: {fund_train_all.size(0)} rows, {nc} cols — {', '.join(col_info)}")
                        for d in datas:
                            if "fund" in d.node_types and hasattr(d["fund"], 'x') and d["fund"].x is not None:
                                x = d["fund"].x
                                # Winsorize per column where needed
                                for j in range(x.size(1)):
                                    if stats["wins_flags"][j]:
                                        x[:, j] = torch.clamp(x[:, j], min=stats["q_low"][j], max=stats["q_high"][j])
                                # Scale
                                d["fund"].x = (x - stats["centers"]) / (stats["scales"] + 1e-6)
                else:
                    # Optional global winsorization before chosen scaling
                    if _apply_winsorization():
                        pct_low, pct_high = _winsorization_limits()
                        for col in range(fund_train_all.size(1)):
                            col_data = fund_train_all[:, col]
                            ql = torch.quantile(col_data, pct_low / 100.0)
                            qh = torch.quantile(col_data, pct_high / 100.0)
                            fund_train_all[:, col] = torch.clamp(col_data, min=ql, max=qh)

                    if scaling_method == "robust":
                        col_center = torch.median(fund_train_all, dim=0)[0]
                        col_mad = torch.median(torch.abs(fund_train_all - col_center), dim=0)[0]
                        col_mad[col_mad == 0] = 1.0
                        col_scale = col_mad
                    else:  # zscore
                        col_center = fund_train_all.mean(dim=0)
                        col_scale = fund_train_all.std(dim=0, unbiased=False)
                        col_scale[col_scale == 0] = 1.0

                    for d in datas:
                        if "fund" in d.node_types and hasattr(d["fund"], 'x') and d["fund"].x is not None:
                            d["fund"].x = (d["fund"].x - col_center) / (col_scale + 1e-6)

            if len(stock_train_list) > 0:
                stock_train_all = torch.cat(stock_train_list, dim=0)

                if scaling_method == "auto":
                    stats = compute_auto_stats(stock_train_all)
                    if stats is not None:
                        for d in datas:
                            if "stock" in d.node_types and hasattr(d["stock"], 'x') and d["stock"].x is not None:
                                x = d["stock"].x
                                # Winsorize per column where needed
                                for j in range(x.size(1)):
                                    if stats["wins_flags"][j]:
                                        x[:, j] = torch.clamp(x[:, j], min=stats["q_low"][j], max=stats["q_high"][j])
                                # Scale
                                d["stock"].x = (x - stats["centers"]) / (stats["scales"] + 1e-6)
                else:
                    # Optional global winsorization before chosen scaling
                    if _apply_winsorization():
                        pct_low, pct_high = _winsorization_limits()
                        for col in range(stock_train_all.size(1)):
                            col_data = stock_train_all[:, col]
                            ql = torch.quantile(col_data, pct_low / 100.0)
                            qh = torch.quantile(col_data, pct_high / 100.0)
                            stock_train_all[:, col] = torch.clamp(col_data, min=ql, max=qh)

                    if scaling_method == "robust":
                        col_center = torch.median(stock_train_all, dim=0)[0]
                        col_mad = torch.median(torch.abs(stock_train_all - col_center), dim=0)[0]
                        col_mad[col_mad == 0] = 1.0
                        col_scale = col_mad
                    else:  # zscore
                        col_center = stock_train_all.mean(dim=0)
                        col_scale = stock_train_all.std(dim=0, unbiased=False)
                        col_scale[col_scale == 0] = 1.0

                    for d in datas:
                        if "stock" in d.node_types and hasattr(d["stock"], 'x') and d["stock"].x is not None:
                            d["stock"].x = (d["stock"].x - col_center) / (col_scale + 1e-6)

        # ------------------------------------------------------------------
        # Optional: train-only clipping + scaling of fund->stock edge weights
        # ------------------------------------------------------------------
        def _edge_weight_clip_pct() -> float:
            return float(os.environ.get("EDGE_WEIGHT_CLIP_PCT", "99.5"))

        if self.task in ("link_weight", "link_weight_delta_cls"):
            target_etype = ("fund", "holds_stock", "stock")
            train_indices = list(range(time_window, train_end + 1))
            train_weights = []
            for k in train_indices:
                if target_etype in datas[k].edge_types and hasattr(datas[k][target_etype], "edge_attr"):
                    ea = datas[k][target_etype].edge_attr
                    if ea is not None and ea.numel() > 0:
                        train_weights.append(ea)
            if len(train_weights) > 0:
                all_train_w = torch.cat(train_weights)
                pct = _edge_weight_clip_pct()
                clip_val = torch.quantile(all_train_w, pct / 100.0).item()
                if clip_val <= 0:
                    clip_val = max(all_train_w.mean().item(), 1e-3)
                self.edge_weight_clip = clip_val
                self.edge_weight_clip_pct = pct
                for d in datas:
                    if target_etype in d.edge_types and hasattr(d[target_etype], "edge_attr"):
                        w = d[target_etype].edge_attr
                        if w is None or w.numel() == 0:
                            continue
                        w = torch.clamp(w, max=clip_val)
                        d[target_etype].edge_attr = w / (clip_val + 1e-9)
                print(f"Applied edge weight scaling ({self.task}): clip P{pct}={clip_val:.4f}, scaled to [0,1]")

        # Build evaluation/label objects
        if self.task == "regression":
            eval_datas = [get_eval_data(data) for data in datas]  # fund nodes for regression
        elif self.task == "link":
            # Link prediction: use fund->stock at next period as labels; negatives via hetero_linksplit
            # Follow ecomm pattern: eval_datas should be HeteroData objects, not Data objects
            eval_datas = []
            self.eval_etype = target_etype = ('fund', 'holds_stock', 'stock')

            def _active_idx(tensor_mask, num_nodes):
                if tensor_mask is None:
                    return torch.arange(num_nodes, dtype=torch.long)
                return torch.nonzero(tensor_mask, as_tuple=False).view(-1)

            def _filter_and_remap_edges(edge_index, src_mask, dst_mask):
                # Select edges whose endpoints are active
                keep = src_mask[edge_index[0]] & dst_mask[edge_index[1]]
                ei = edge_index[:, keep]
                # DO NOT COMPACT - keep unified indices for temporal continuity
                # Just filter to active nodes and return
                n_fund = int(src_mask.numel())
                n_stock = int(dst_mask.numel())
                return ei, n_fund, n_stock

            for k in range(len(datas)):
                # Use current-period graph's fund->stock edges as positives for period k
                hg = HeteroData()
                hg.timestamp = k
                fund_mask = datas[k]['fund'].present_mask if hasattr(datas[k]['fund'], 'present_mask') else None
                stock_mask = datas[k]['stock'].present_mask if hasattr(datas[k]['stock'], 'present_mask') else None

                if target_etype in datas[k].edge_types:
                    ei, n_fund, n_stock = _filter_and_remap_edges(
                        datas[k][target_etype].edge_index,
                        fund_mask if fund_mask is not None else torch.ones(datas[k]['fund'].num_nodes, dtype=torch.bool),
                        stock_mask if stock_mask is not None else torch.ones(datas[k]['stock'].num_nodes, dtype=torch.bool),
                    )
                    hg[target_etype].edge_index = ei
                    hg['fund'].num_nodes = int(n_fund)
                    hg['stock'].num_nodes = int(n_stock)
                else:
                    hg[target_etype].edge_index = th.zeros((2,0), dtype=th.long)
                    hg['fund'].num_nodes = int(datas[k]['fund'].num_nodes)
                    hg['stock'].num_nodes = int(datas[k]['stock'].num_nodes)
                # If no edges, skip hetero_linksplit to avoid empty-axis failure
                if hg[target_etype].edge_index.numel() == 0:
                    hg[target_etype].edge_label_index = th.zeros((2,0), dtype=th.long)
                    hg[target_etype].edge_label = th.zeros(0, dtype=th.float32)
                    hg[target_etype].timestamp = k
                else:
                    # Run hetero_linksplit to add edge_label_index/edge_label (modifies in place)
                    # Use preserve_indices=True to maintain temporal continuity with unified node IDs
                    hg = hetero_linksplit(hg, target_etype, preserve_indices=True)
                    # Verify attributes were set correctly
                    if not hasattr(hg[target_etype], 'edge_label_index'):
                        raise ValueError(f"hetero_linksplit failed to set edge_label_index for period {k}")
                    if not hasattr(hg[target_etype], 'edge_label'):
                        raise ValueError(f"hetero_linksplit failed to set edge_label for period {k}")
                    hg[target_etype].timestamp = k
                # Keep as HeteroData (like ecomm does), not convert to Data
                eval_datas.append(hg)
        elif self.task == "link_weight":
            # Edge-weight regression: fund->stock edge_attr as labels, no negative sampling
            eval_datas = []
            self.eval_etype = target_etype = ('fund', 'holds_stock', 'stock')

            def _active_idx(tensor_mask, num_nodes):
                if tensor_mask is None:
                    return torch.arange(num_nodes, dtype=torch.long)
                return torch.nonzero(tensor_mask, as_tuple=False).view(-1)

            def _filter_and_remap_edges(edge_index, edge_attr, src_mask, dst_mask):
                # Filter edges to only those between active nodes
                keep = src_mask[edge_index[0]] & dst_mask[edge_index[1]]
                ei = edge_index[:, keep]
                ea = edge_attr[keep] if edge_attr is not None else None
                
                # DO NOT COMPACT - keep unified index space
                # Just return the filtered edges with original indices
                src_active = _active_idx(src_mask, int(src_mask.numel()))
                dst_active = _active_idx(dst_mask, int(dst_mask.numel()))
                
                # For compatibility, return num active nodes (though we don't compact)
                return ei, ea, src_active.numel(), dst_active.numel(), None, None

            for k in range(len(datas)):
                # Predict next-period weights: labels come from snapshot (k+1), last step falls back to last snapshot
                label_idx = min(k + 1, len(datas) - 1)
                hg = HeteroData()
                # By default, restrict to active nodes in that snapshot.
                use_present_mask = os.environ.get("USE_PRESENT_MASK_LINKWEIGHT", "1").strip() == "1"
                fund_mask = datas[label_idx]['fund'].present_mask if (use_present_mask and hasattr(datas[label_idx]['fund'], 'present_mask')) else None
                stock_mask = datas[label_idx]['stock'].present_mask if (use_present_mask and hasattr(datas[label_idx]['stock'], 'present_mask')) else None

                if target_etype in datas[label_idx].edge_types:
                    edge_attr = datas[label_idx][target_etype].edge_attr if hasattr(datas[label_idx][target_etype], 'edge_attr') else None
                    ei, ea, n_fund, n_stock, src_map, dst_map = _filter_and_remap_edges(
                        datas[label_idx][target_etype].edge_index,
                        edge_attr,
                        fund_mask if fund_mask is not None else torch.ones(datas[label_idx]['fund'].num_nodes, dtype=torch.bool),
                        stock_mask if stock_mask is not None else torch.ones(datas[label_idx]['stock'].num_nodes, dtype=torch.bool),
                    )
                    hg[target_etype].edge_index = ei
                    if ea is None:
                        hg[target_etype].edge_attr = torch.zeros(ei.shape[1], dtype=torch.float32)
                    else:
                        hg[target_etype].edge_attr = ea
                    # Use unified node counts (not compacted)
                    hg['fund'].num_nodes = int(datas[label_idx]['fund'].num_nodes)
                    hg['stock'].num_nodes = int(datas[label_idx]['stock'].num_nodes)
                    # Current-period weights aligned to label edges (for turnover)
                    cur_weights = torch.zeros(ei.shape[1], dtype=torch.float32)
                    current_idx = k  # snapshot at time t
                    if target_etype in datas[current_idx].edge_types:
                        cur_edge_attr = datas[current_idx][target_etype].edge_attr if hasattr(datas[current_idx][target_etype], 'edge_attr') else None
                        cur_edge_index = datas[current_idx][target_etype].edge_index
                        if cur_edge_attr is not None and cur_edge_attr.numel() > 0:
                            # Since we're not compacting, indices are already in unified space
                            # Build dict: (src, dst) -> weight
                            pair_to_w = {}
                            for idx in range(cur_edge_index.shape[1]):
                                u = int(cur_edge_index[0, idx].item())
                                v = int(cur_edge_index[1, idx].item())
                                w_val = float(cur_edge_attr[idx].item())
                                pair_to_w[(u, v)] = w_val
                            
                            # Match with target edges
                            for idx_edge in range(ei.shape[1]):
                                key = (int(ei[0, idx_edge].item()), int(ei[1, idx_edge].item()))
                                if key in pair_to_w:
                                    cur_weights[idx_edge] = pair_to_w[key]
                    hg[target_etype].edge_current = cur_weights
                else:
                    hg[target_etype].edge_index = th.zeros((2,0), dtype=th.long)
                    hg[target_etype].edge_attr = th.zeros(0, dtype=th.float32)
                    hg[target_etype].edge_current = th.zeros(0, dtype=th.float32)
                    hg['fund'].num_nodes = int(datas[k]['fund'].num_nodes)
                    hg['stock'].num_nodes = int(datas[k]['stock'].num_nodes)

                # For edge regression, set labels directly from edge_attr and use edge_index as label index
                hg[target_etype].edge_label_index = hg[target_etype].edge_index
                # Attach current-period weights for turnover smoothing
                if hasattr(datas[label_idx][target_etype], "edge_attr") and target_etype in datas[label_idx].edge_types:
                    # Default to zeros if not overwritten below
                    if not hasattr(hg[target_etype], "edge_current"):
                        hg[target_etype].edge_current = torch.zeros(hg[target_etype].edge_attr.shape[0], dtype=torch.float32)
                # For edge regression, set labels directly from edge_attr and use edge_index as label index
                hg[target_etype].edge_label = hg[target_etype].edge_attr
                eval_datas.append(hg)
        elif self.task == "link_weight_delta_cls":
            # Edge-weight delta 4-class classification (Decrease/Stable/Increase/Entry)
            eval_datas = []
            self.eval_etype = target_etype = ('fund', 'holds_stock', 'stock')

            def _active_idx(tensor_mask, num_nodes):
                if tensor_mask is None:
                    return torch.arange(num_nodes, dtype=torch.long)
                return torch.nonzero(tensor_mask, as_tuple=False).view(-1)

            def _filter_and_remap_edges(edge_index, edge_attr, src_mask, dst_mask):
                keep = src_mask[edge_index[0]] & dst_mask[edge_index[1]]
                ei = edge_index[:, keep]
                ea = edge_attr[keep] if edge_attr is not None else None
                src_active = _active_idx(src_mask, int(src_mask.numel()))
                dst_active = _active_idx(dst_mask, int(dst_mask.numel()))
                return ei, ea, src_active.numel(), dst_active.numel(), None, None

            # Collect train deltas grouped by fund to compute fund-specific threshold tau
            fund_delta_abs_dict = {}  # fund_id -> list of |delta| values
            for k in range(time_window, train_end + 1):
                label_idx = min(k + 1, len(datas) - 1)
                cur_idx = k
                if target_etype not in datas[label_idx].edge_types:
                    continue
                edge_attr_next = datas[label_idx][target_etype].edge_attr if hasattr(datas[label_idx][target_etype], "edge_attr") else None
                edge_index_next = datas[label_idx][target_etype].edge_index
                fund_mask = datas[label_idx]['fund'].present_mask if hasattr(datas[label_idx]['fund'], 'present_mask') else torch.ones(datas[label_idx]['fund'].num_nodes, dtype=torch.bool)
                stock_mask = datas[label_idx]['stock'].present_mask if hasattr(datas[label_idx]['stock'], 'present_mask') else torch.ones(datas[label_idx]['stock'].num_nodes, dtype=torch.bool)
                ei_next, ea_next, _, _, _, _ = _filter_and_remap_edges(edge_index_next, edge_attr_next, fund_mask, stock_mask)
                cur_map = {}
                if target_etype in datas[cur_idx].edge_types and hasattr(datas[cur_idx][target_etype], "edge_attr"):
                    cur_ei = datas[cur_idx][target_etype].edge_index
                    cur_ea = datas[cur_idx][target_etype].edge_attr
                    for idx_edge in range(cur_ei.shape[1]):
                        u = int(cur_ei[0, idx_edge].item())
                        v = int(cur_ei[1, idx_edge].item())
                        cur_map[(u, v)] = float(cur_ea[idx_edge].item())
                cur_w = torch.zeros(ei_next.shape[1], dtype=torch.float32)
                if ei_next.shape[1] > 0:
                    for idx_edge in range(ei_next.shape[1]):
                        key = (int(ei_next[0, idx_edge].item()), int(ei_next[1, idx_edge].item()))
                        if key in cur_map:
                            cur_w[idx_edge] = cur_map[key]
                if ea_next is not None and ea_next.numel() > 0 and ei_next.shape[1] > 0:
                    delta_abs = (ea_next - cur_w).abs()
                    fund_ids = ei_next[0]  # Fund IDs are in row 0
                    # Group deltas by fund
                    for idx_edge in range(ei_next.shape[1]):
                        fund_id = int(fund_ids[idx_edge].item())
                        if fund_id not in fund_delta_abs_dict:
                            fund_delta_abs_dict[fund_id] = []
                        fund_delta_abs_dict[fund_id].append(float(delta_abs[idx_edge].item()))

            # Compute fund-specific tau (P70 of |Δw| per fund)
            fund_tau_dict = {}  # fund_id -> tau value
            pct = float(os.environ.get("EDGE_DELTA_PCT", "70.0"))  # Changed default to 70.0
            tau_abs = float(os.environ.get("EDGE_DELTA_ABS", "-1.0"))
            
            if tau_abs > 0:
                # Use absolute tau for all funds
                for fund_id in fund_delta_abs_dict.keys():
                    fund_tau_dict[fund_id] = tau_abs
                print(f"[delta-cls] Using absolute tau={tau_abs:.4f} for all funds")
            elif len(fund_delta_abs_dict) > 0:
                # Compute P70(|Δw|) per fund
                for fund_id, delta_abs_list in fund_delta_abs_dict.items():
                    if len(delta_abs_list) > 0:
                        delta_tensor = torch.tensor(delta_abs_list, dtype=torch.float32)
                        tau = torch.quantile(delta_tensor, pct / 100.0).item()
                        fund_tau_dict[fund_id] = tau
                    else:
                        fund_tau_dict[fund_id] = 0.0
                
                # Print statistics
                tau_values = list(fund_tau_dict.values())
                if len(tau_values) > 0:
                    tau_tensor = torch.tensor(tau_values)
                    print(f"[delta-cls] Using fund-specific tau=P{pct}(|Δw|)")
                    print(f"  Number of funds: {len(fund_tau_dict)}")
                    print(f"  Tau stats: min={tau_tensor.min().item():.4f}, "
                          f"median={tau_tensor.median().item():.4f}, "
                          f"max={tau_tensor.max().item():.4f}, "
                          f"mean={tau_tensor.mean().item():.4f}")
            else:
                print("[delta-cls] No train deltas found; tau defaulted to 0.0 for all funds")
                fund_tau_dict = {}
            
            # Compute default tau (median of all fund taus) for funds not seen in training
            tau_values_list = [t for t in fund_tau_dict.values() if t > 0]
            default_tau = torch.tensor(tau_values_list).median().item() if len(tau_values_list) > 0 else 0.0
            if default_tau > 0:
                print(f"  Default tau (median) for unseen funds: {default_tau:.4f}")
            
            # Store fund_tau_dict and default_tau in dataset for persistence baseline
            self.fund_tau_dict = fund_tau_dict
            self.default_tau = default_tau

            for k in range(len(datas)):
                label_idx = min(k + 1, len(datas) - 1)
                hg = HeteroData()
                fund_mask = datas[label_idx]['fund'].present_mask if hasattr(datas[label_idx]['fund'], 'present_mask') else torch.ones(datas[label_idx]['fund'].num_nodes, dtype=torch.bool)
                stock_mask = datas[label_idx]['stock'].present_mask if hasattr(datas[label_idx]['stock'], 'present_mask') else torch.ones(datas[label_idx]['stock'].num_nodes, dtype=torch.bool)

                if target_etype in datas[label_idx].edge_types:
                    edge_attr = datas[label_idx][target_etype].edge_attr if hasattr(datas[label_idx][target_etype], 'edge_attr') else None
                    ei, ea, n_fund, n_stock, src_map, dst_map = _filter_and_remap_edges(
                        datas[label_idx][target_etype].edge_index,
                        edge_attr,
                        fund_mask,
                        stock_mask,
                    )
                    hg[target_etype].edge_index = ei
                    hg['fund'].num_nodes = int(datas[label_idx]['fund'].num_nodes)
                    hg['stock'].num_nodes = int(datas[label_idx]['stock'].num_nodes)
                    if ea is None:
                        ea = torch.zeros(ei.shape[1], dtype=torch.float32)
                    hg[target_etype].edge_attr = ea
                    # Current-period weights aligned to target edges
                    cur_weights = torch.zeros(ei.shape[1], dtype=torch.float32)
                    current_idx = k
                    if target_etype in datas[current_idx].edge_types and hasattr(datas[current_idx][target_etype], "edge_attr"):
                        cur_edge_attr = datas[current_idx][target_etype].edge_attr
                        cur_edge_index = datas[current_idx][target_etype].edge_index
                        pair_to_w = {}
                        for idx_edge in range(cur_edge_index.shape[1]):
                            u = int(cur_edge_index[0, idx_edge].item())
                            v = int(cur_edge_index[1, idx_edge].item())
                            pair_to_w[(u, v)] = float(cur_edge_attr[idx_edge].item())
                        for idx_edge in range(ei.shape[1]):
                            key = (int(ei[0, idx_edge].item()), int(ei[1, idx_edge].item()))
                            if key in pair_to_w:
                                cur_weights[idx_edge] = pair_to_w[key]
                    hg[target_etype].edge_current = cur_weights
                    # Build delta labels using fund-specific tau
                    delta = ea - cur_weights
                    labels_cls = torch.zeros(ea.shape[0], dtype=torch.long)
                    entry_mask = (cur_weights <= 1e-9) & (ea > 0)
                    labels_cls[entry_mask] = 3  # entry
                    
                    # Use fund-specific tau for non-entry edges
                    if len(fund_tau_dict) > 0 and ei.shape[1] > 0:
                        fund_ids = ei[0]  # Fund IDs are in row 0
                        for idx_edge in range(ei.shape[1]):
                            if entry_mask[idx_edge]:
                                continue  # Already set to Entry (3)
                            fund_id = int(fund_ids[idx_edge].item())
                            tau = fund_tau_dict.get(fund_id, default_tau)  # Use default_tau for unseen funds
                            delta_val = delta[idx_edge].item()
                            if tau > 0:
                                if delta_val < -tau:
                                    labels_cls[idx_edge] = 0  # decrease
                                elif delta_val > tau:
                                    labels_cls[idx_edge] = 2  # increase
                                else:
                                    labels_cls[idx_edge] = 1  # stable
                            else:
                                # No tau: treat any change as increase/decrease, else stable
                                if delta_val < 0:
                                    labels_cls[idx_edge] = 0
                                elif delta_val > 0:
                                    labels_cls[idx_edge] = 2
                                else:
                                    labels_cls[idx_edge] = 1
                    else:
                        # Fallback: no fund-specific tau, use global logic
                        if len(fund_tau_dict) == 0:
                            # No tau: treat any change as increase/decrease, else stable
                            labels_cls[(delta < 0) & (~entry_mask)] = 0
                            labels_cls[(delta == 0) & (~entry_mask)] = 1
                            labels_cls[(delta > 0) & (~entry_mask)] = 2
                    hg[target_etype].edge_label_index = hg[target_etype].edge_index
                    hg[target_etype].edge_label = labels_cls
                else:
                    hg[target_etype].edge_index = th.zeros((2,0), dtype=th.long)
                    hg[target_etype].edge_attr = th.zeros(0, dtype=th.float32)
                    hg[target_etype].edge_current = th.zeros(0, dtype=th.float32)
                    hg[target_etype].edge_label_index = th.zeros((2,0), dtype=th.long)
                    hg[target_etype].edge_label = th.zeros(0, dtype=th.long)
                    hg['fund'].num_nodes = int(datas[k]['fund'].num_nodes)
                    hg['stock'].num_nodes = int(datas[k]['stock'].num_nodes)
                eval_datas.append(hg)
            
            # Print class distribution for delta classification
            if self.task == "link_weight_delta_cls":
                all_labels = []
                train_labels = []
                val_labels = []
                test_labels = []
                for k in range(len(eval_datas)):
                    if target_etype in eval_datas[k].edge_types:
                        labels = eval_datas[k][target_etype].edge_label
                        if labels.numel() > 0:
                            all_labels.append(labels)
                            if time_window <= k <= train_end:
                                train_labels.append(labels)
                            elif val_start <= k <= val_end:
                                val_labels.append(labels)
                            elif test_start <= k <= test_end:
                                test_labels.append(labels)
                if len(all_labels) > 0:
                    all_labels_cat = torch.cat(all_labels)
                    train_labels_cat = torch.cat(train_labels) if len(train_labels) > 0 else torch.tensor([])
                    val_labels_cat = torch.cat(val_labels) if len(val_labels) > 0 else torch.tensor([])
                    test_labels_cat = torch.cat(test_labels) if len(test_labels) > 0 else torch.tensor([])
                    
                    def _print_dist(name, labels_tensor):
                        if labels_tensor.numel() == 0:
                            return
                        total = labels_tensor.numel()
                        counts = torch.bincount(labels_tensor, minlength=4)
                        print(f"\n[{name}] Class Distribution:")
                        class_names = ["Decrease (0)", "Stable (1)", "Increase (2)", "Entry (3)"]
                        for cls in range(4):
                            count = counts[cls].item()
                            pct = 100.0 * count / total
                            print(f"  {class_names[cls]}: {count:8d} ({pct:6.2f}%)")
                        print(f"  Total: {total:8d}")
                    
                    print("\n" + "="*70)
                    print("DELTA-4-CLASS DISTRIBUTION")
                    print("="*70)
                    _print_dist("ALL", all_labels_cat)
                    _print_dist("TRAIN", train_labels_cat)
                    _print_dist("VAL", val_labels_cat)
                    _print_dist("TEST", test_labels_cat)
                    print("="*70 + "\n")

        # Optional target transformation (e.g., log-shift) with train-split-safe offset
        def _target_transform_mode() -> str:
            return os.environ.get("TARGET_TRANSFORM", "none").strip().lower()

        if _target_transform_mode() == "log_shift":
            # Determine train indices (same definition as used elsewhere)
            train_indices = list(range(time_window, train_end + 1))

            # Collect training targets from eval_datas (already selected by TARGET_MODE/TARGET_VALUE_SCALE)
            train_y_list = []
            for k in train_indices:
                try:
                    yk = eval_datas[k].y
                    if isinstance(yk, torch.Tensor) and yk.numel() > 0:
                        train_y_list.append(yk)
                except Exception:
                    pass

            # Choose offset mode: constant or based on training min (no temporal leakage)
            mode = os.environ.get("LOG_SHIFT_MODE", "constant").strip().lower()
            eps = float(os.environ.get("LOG_SHIFT_EPS", "0.001"))
            if mode == "train_min" and len(train_y_list) > 0:
                train_all = torch.cat(train_y_list, dim=0)
                # nan-safe min
                train_min = torch.min(train_all[~torch.isnan(train_all)])
                offset = float(max(1e-12, -float(train_min) + eps))
            else:
                offset = float(os.environ.get("LOG_SHIFT_OFFSET", "1.1"))

            # Apply transform to all eval_datas; preserve original target for downstream metrics
            for ed in eval_datas:
                if hasattr(ed, "y") and isinstance(ed.y, torch.Tensor):
                    ed.y_raw_target = ed.y.clone()
                    # ensure strictly positive before log
                    ed.y = torch.log(torch.clamp(ed.y + offset, min=1e-12))
                    ed.y_log = ed.y.clone()
                    # Attach transform metadata for downstream inverse-transform in evaluation
                    ed.target_transform = "log_shift"
                    ed.target_offset = float(offset)

            # Bookkeeping for downstream consumers
            self.target_transform = "log_shift"
            self.target_offset = offset

        self.datas = datas
        self.eval_datas = eval_datas

        # Handle time merging like ecomm
        if is_dynamic:
            time_merge = lambda x: x
        else:
            time_merge = time_merge_edge_time

        self.time_dataset = {}

        if self.task == "regression":
            # Train dataset - no overlap with future periods
            self.time_dataset["train"] = [
                (time_merge([datas[i] for i in range(k - time_window, k)]), eval_datas[k])
                for k in range(time_window, train_end + 1)
            ]

            # Val dataset - starts after gap, no overlap with train or test
            self.time_dataset["val"] = [
                (time_merge([datas[i] for i in range(k - time_window, k)]), eval_datas[k])
                for k in range(val_start, val_end + 1)
            ]

            # Test dataset - starts after gap, no overlap with train or val
            self.time_dataset["test"] = [
                (time_merge([datas[i] for i in range(k - time_window, k)]), eval_datas[k])
                for k in range(test_start, test_end + 1)
            ]
        else:
            # Link task: follow Ecomm style. Train as list for resampling; val/test as single tuples.
            self.time_dataset["train"] = [
                (time_merge([datas[i] for i in range(k - time_window, k)]), eval_datas[k])
                for k in range(time_window, train_end + 1)
            ]
            self.time_dataset["val"] = [
                (time_merge([datas[i] for i in range(k - time_window, k)]), eval_datas[k])
                for k in range(val_start, val_end + 1)
            ]
            self.time_dataset["test"] = [
                (time_merge([datas[i] for i in range(k - time_window, k)]), eval_datas[k])
                for k in range(test_start, test_end + 1)
            ]

        for split in "train val test".split():
            print(f"#split {split} = {len(self.time_dataset[split])}")

        print(
            f"""Funds Dataset(T={len(times)},metadata={self.metadata},dataset={dataset},
            )"""
        )

        # ------------------------------------------------------------------
        # Optional DGL template graph for SEHTGNN_LLM
        # ------------------------------------------------------------------
        # Some models (e.g., SEHTGNN_LLM) expect a DGL heterograph with
        # time-sliced edges (etype_t{t}) and per-time node features (t0..t{T-1}).
        # We build a single representative template graph from the first
        # available training window so that load_model can pass it into the
        # constructor. Per-batch graphs will still be constructed on-the-fly
        # inside the model wrapper.
        try:
            if len(self.time_dataset.get("train", [])) > 0:
                support_example = self.time_dataset["train"][0][0]
                # Dynamic case: list of HeteroData snapshots; static: single HeteroData
                if isinstance(support_example, (list, tuple)):
                    pyg_list = support_example
                else:
                    pyg_list = [support_example]

                hetero_dict = {}
                # Build typed edges with explicit time suffix, e.g. holds_stock_t0
                for t, hg in enumerate(pyg_list):
                    for (src_type, rel, dst_type) in hg.edge_types:
                        edge_index = hg[(src_type, rel, dst_type)].edge_index
                        src = edge_index[0].cpu()
                        dst = edge_index[1].cpu()
                        etype_name = f"{rel}_t{t}"
                        hetero_dict[(src_type, etype_name, dst_type)] = (src, dst)

                # Use node cardinalities from the first snapshot
                num_nodes_dict = {
                    ntype: int(pyg_list[0][ntype].num_nodes)
                    for ntype in pyg_list[0].node_types
                }
                base_graph_dgl = dgl.heterograph(hetero_dict, num_nodes_dict=num_nodes_dict)

                # Attach per-time node features t0..t{T-1}
                for t, hg in enumerate(pyg_list):
                    for ntype in base_graph_dgl.ntypes:
                        if ntype in hg.node_types and hasattr(hg[ntype], "x"):
                            base_graph_dgl.nodes[ntype].data[f"t{t}"] = hg[ntype].x
                        else:
                            # If a node type is missing, fall back to zeros
                            feat_dim = (
                                base_graph_dgl.nodes[ntype].data[f"t0"].shape[1]
                                if f"t0" in base_graph_dgl.nodes[ntype].data
                                else 1
                            )
                            base_graph_dgl.nodes[ntype].data[f"t{t}"] = torch.zeros(
                                base_graph_dgl.num_nodes(ntype), feat_dim
                            )

                # Expose template graph for SEHTGNN_LLM integration
                self.base_graph_dgl = base_graph_dgl
        except Exception as e:
            # Keep FundsUniDataset usable even if DGL construction fails.
            print(f"⚠️  Failed to build base_graph_dgl for FundsUniDataset: {e}")

    @staticmethod
    def _to_data(storage):
        """Convert EdgeStorage to Data object safely - ensure all required attributes exist"""
        data = Data()
        # Get device from edge_index if it exists
        device = getattr(storage, 'edge_index', torch.zeros(1, dtype=torch.long)).device if hasattr(storage, 'edge_index') else torch.device('cpu')
        
        # Copy edge_index (should always exist)
        if hasattr(storage, 'edge_index'):
            data.edge_index = storage.edge_index.clone()
        else:
            data.edge_index = torch.zeros((2, 0), dtype=torch.long).to(device)
        
        # Copy or create edge_label_index
        if hasattr(storage, 'edge_label_index'):
            data.edge_label_index = storage.edge_label_index.clone()
        else:
            # Create empty if missing
            data.edge_label_index = torch.zeros((2, 0), dtype=torch.long).to(device)
        
        # Copy or create edge_label
        if hasattr(storage, 'edge_label'):
            data.edge_label = storage.edge_label.clone()
        else:
            # Create empty if missing
            data.edge_label = torch.zeros(0, dtype=torch.float).to(device)
        
        # Copy current weights if present (used for turnover in link_weight)
        if hasattr(storage, 'edge_current'):
            data.edge_current = storage.edge_current.clone()
        else:
            data.edge_current = torch.zeros(data.edge_label.shape[0], dtype=torch.float).to(device)
        
        # Verify the Data object has the attributes
        assert hasattr(data, 'edge_label_index'), "edge_label_index not set in Data object"
        assert hasattr(data, 'edge_label'), "edge_label not set in Data object"
        if hasattr(storage, 'timestamp'):
            data.timestamp = storage.timestamp
        
        return data

    @property
    def test_dataset(self):
        if self.task in ("link", "link_weight", "link_weight_delta_cls"):
            # For link-style tasks, return list of tuples with explicit edge type access
            result = []
            for d in self.time_dataset["test"]:
                hg = d[1]  # HeteroData
                if self.eval_etype in hg.edge_types:
                    # Convert storage to Data object to avoid GlobalStorage issues
                    result.append((d[0], self._to_data(hg[self.eval_etype])))
                else:
                    raise ValueError(f"Edge type {self.eval_etype} not found in test HeteroData")
            return result
        else:
            test_data = self.time_dataset["test"][0][0]
            test_eval = self.time_dataset["test"][0][1]
            return test_data, test_eval

    @property
    def val_dataset(self):
        if self.task in ("link", "link_weight", "link_weight_delta_cls"):
            # For link-style tasks, return list of tuples with explicit edge type access
            result = []
            for d in self.time_dataset["val"]:
                hg = d[1]  # HeteroData
                if self.eval_etype in hg.edge_types:
                    # Convert storage to Data object to avoid GlobalStorage issues
                    result.append((d[0], self._to_data(hg[self.eval_etype])))
                else:
                    raise ValueError(f"Edge type {self.eval_etype} not found in val HeteroData")
            return result
        else:
            val_data = self.time_dataset["val"][0][0]
            val_eval = self.time_dataset["val"][0][1]
            return val_data, val_eval

    @property
    def train_dataset(self):
        print(f"[train_dataset] PROPERTY CALLED - task={self.task}, task type={type(self.task)}")
        import sys
        sys.stdout.flush()
        if self.task in ("link", "link_weight", "link_weight_delta_cls"):
            print(f"[train_dataset] Entering link task branch")
            sys.stdout.flush()
            # Follow ecomm pattern: access edge type from HeteroData
            data = [d[0] for d in self.time_dataset["train"]]
            # Resample negatives if needed (like ecomm's shift_negetive_sample)
            if self.task == "link" and self.resample_train_neg:
                [self.shift_negetive_sample(d[1]) for d in self.time_dataset["train"]]
            # Access edge type storage from HeteroData (like ecomm does with d[1]["interact"])
            eval_datas = []
            for d in self.time_dataset["train"]:
                hg = d[1]  # HeteroData
                if self.eval_etype in hg.edge_types:
                    # Get the storage object
                    storage = hg[self.eval_etype]
                    print(f"[train_dataset] storage type: {type(storage)}, storage class: {storage.__class__.__name__}")
                    print(f"[train_dataset] has edge_label_index: {hasattr(storage, 'edge_label_index')}")
                    if hasattr(storage, 'edge_label_index'):
                        print(f"[train_dataset] edge_label_index shape: {storage.edge_label_index.shape}")
                    # Convert storage to Data object to avoid GlobalStorage issues
                    eval_data = self._to_data(storage)
                    print(f"[train_dataset] eval_data type: {type(eval_data)}")
                    print(f"[train_dataset] eval_data has edge_label_index: {hasattr(eval_data, 'edge_label_index')}")
                    if hasattr(eval_data, 'edge_label_index'):
                        print(f"[train_dataset] eval_data.edge_label_index shape: {eval_data.edge_label_index.shape}")
                    eval_datas.append(eval_data)
                else:
                    # This shouldn't happen, but handle gracefully
                    raise ValueError(f"Edge type {self.eval_etype} not found in HeteroData. Available: {hg.edge_types}")
            ret = list(zip(data, eval_datas))
        else:
            data = [d[0] for d in self.time_dataset["train"]]
            eval_datas = [d[1] for d in self.time_dataset["train"]]
            ret = list(zip(data, eval_datas))
        if self.shuffle:
            random.shuffle(ret)
        return ret
    
    def shift_negetive_sample(self, coauthor_data):
        """Resample negatives in place (like ecomm does)"""
        hetero_linksplit(coauthor_data, self.eval_etype, inplace=True)

    @staticmethod
    def _time_select_funds(dataset, t):
        """Custom time selection that preserves node attributes like y."""
        dt = HeteroData()
        d = dataset
        
        # Define the nodes we want to keep (drop other_asset and manager)
        keep_node_types = {'fund', 'stock'}
        
        # Copy node features and attributes (only for selected node types)
        for ntype, value in d.x_dict.items():
            if ntype in keep_node_types:
                dt[ntype].x = value
                # Copy all node attributes including y
                for key in d[ntype].keys():
                    if key not in ['x', 'num_nodes']:
                        dt[ntype][key] = d[ntype][key]
                if "num_nodes" in d[ntype].keys():
                    dt[ntype].num_nodes = d[ntype].num_nodes
        
        # Define the edges we want to keep (only fund-stock relations)
        keep_edge_types = {
            ('fund', 'holds_stock', 'stock'),
            ('stock', 'rev_holds_stock', 'fund'),
        }
        
        # Copy edges for selected edge types (no time filtering needed)
        for etype in d.edge_types:
            if etype in keep_edge_types:
                dt[etype].edge_index = d[etype].edge_index
                # Copy edge attributes and fix non-positive weights for fund-stock edges
                if hasattr(d[etype], "edge_attr"):
                    edge_attr = d[etype].edge_attr
                    if etype == ("fund", "holds_stock", "stock") and edge_attr.numel() > 0:
                        mean_val = edge_attr.mean()
                        mask = edge_attr <= 0
                        if mask.any():
                            edge_attr = edge_attr.clone()
                            edge_attr[mask] = mean_val
                    dt[etype].edge_attr = edge_attr
                # Add time information if available
                if hasattr(d[etype], 'edge_time'):
                    dt[etype].edge_time = d[etype].edge_time
                else:
                    # Create default edge time if not available
                    num_edges = d[etype].edge_index.shape[1]
                    dt[etype].edge_time = th.zeros(num_edges, dtype=th.long)
        dt.timestamp = t
        return dt

    @staticmethod
    def _time_select_funds_unified(dataset, t, unified_node_sets):
        """Time selection with unified node sets to ensure consistent node counts."""
        dt = HeteroData()
        d = dataset

        # Define the nodes we want to keep (drop other_asset/manager)
        keep_node_types = {'fund', 'stock'}
        
        # Store mapping from local row index to unified index for edge remapping
        # map[ntype] = Tensor of shape (num_local_nodes,) -> unified_index (or -1)
        local_to_unified = {}

        # Create unified node features with padding for missing nodes
        for ntype in keep_node_types:
            if ntype in d.node_types:
                # Get the original features
                original_features = d[ntype].x
                num_local_nodes = original_features.shape[0]
                original_attrs = {key: d[ntype][key] for key in d[ntype].keys() if key not in ['x', 'num_nodes']}

                # Create unified features with padding
                unified_node_ids = unified_node_sets[ntype]
                max_nodes = len(unified_node_ids)
                feature_dim = original_features.shape[1]

                # Initialize with zeros
                unified_features = torch.zeros(max_nodes, feature_dim)
                unified_attrs = {}
                present_mask = torch.zeros(max_nodes, dtype=torch.bool)
                for key, value in original_attrs.items():
                    if isinstance(value, torch.Tensor) and value.dim() == 1:
                        unified_attrs[key] = torch.zeros(max_nodes)
                    elif isinstance(value, torch.Tensor) and value.dim() == 2:
                        unified_attrs[key] = torch.zeros(max_nodes, value.shape[1])
                    else:
                        unified_attrs[key] = value
                
                # Mapping tensor for edges
                # Initialize with -1
                row_map = torch.full((num_local_nodes,), -1, dtype=torch.long)

                # Fill in the actual features for existing nodes
                if 'id_idx' in d[ntype].keys():
                    # Build mapping from global id -> local row index
                    try:
                        id_idx_local = d[ntype]['id_idx'] if isinstance(d[ntype]['id_idx'], torch.Tensor) else d[ntype].id_idx
                    except Exception:
                        id_idx_local = None
                    id2row = {}
                    if isinstance(id_idx_local, torch.Tensor) and id_idx_local.numel() == original_features.shape[0]:
                        for row_i, gid in enumerate(id_idx_local.tolist()):
                            id2row[gid] = row_i
                    
                    for i, gid in enumerate(unified_node_ids):
                        row = id2row.get(gid, None)
                        if row is not None:
                            # Record mapping
                            row_map[row] = i
                            
                            unified_features[i] = original_features[row]
                            for key, value in original_attrs.items():
                                if isinstance(value, torch.Tensor) and value.dim() == 1:
                                    unified_attrs[key][i] = value[row]
                                elif isinstance(value, torch.Tensor) and value.dim() == 2:
                                    unified_attrs[key][i] = value[row]
                            present_mask[i] = True
                else:
                    # Fallback: use local indices
                    for i, node_id in enumerate(unified_node_ids):
                        if node_id < original_features.shape[0]:
                            # Record mapping (node_id IS the local row)
                            row_map[node_id] = i
                            
                            unified_features[i] = original_features[node_id]
                            for key, value in original_attrs.items():
                                if isinstance(value, torch.Tensor) and value.dim() == 1:
                                    unified_attrs[key][i] = value[node_id]
                                elif isinstance(value, torch.Tensor) and value.dim() == 2:
                                    unified_attrs[key][i] = value[node_id]
                            present_mask[i] = True

                # Store mapping
                local_to_unified[ntype] = row_map

                # Set the unified features
                dt[ntype].x = unified_features
                for key, value in unified_attrs.items():
                    dt[ntype][key] = value
                dt[ntype].present_mask = present_mask
                dt[ntype].num_nodes = max_nodes
            else:
                # Node type doesn't exist in this time step, create empty features
                unified_node_ids = unified_node_sets[ntype]
                max_nodes = len(unified_node_ids)
                # Use a default feature dimension (will be set by the model)
                dt[ntype].x = torch.zeros(max_nodes, 1)  # Will be resized by the model
                dt[ntype].y = torch.zeros(max_nodes)  # Default target
                dt[ntype].present_mask = torch.zeros(max_nodes, dtype=torch.bool)
                dt[ntype].num_nodes = max_nodes
                
                local_to_unified[ntype] = None

        # Define the edges we want to keep (only fund-stock relations)
        keep_edge_types = {
            ('fund', 'holds_stock', 'stock'),
            ('stock', 'rev_holds_stock', 'fund'),
        }

        # Copy edges for selected edge types (no time filtering needed)
        for etype in d.edge_types:
            if etype in keep_edge_types:
                src_type, _, dst_type = etype
                src_map = local_to_unified.get(src_type)
                dst_map = local_to_unified.get(dst_type)
                
                # Need both mappings and edges to exist
                if src_map is not None and dst_map is not None and hasattr(d[etype], 'edge_index') and d[etype].edge_index.numel() > 0:
                    src, dst = d[etype].edge_index
                    
                    # Map to unified indices
                    # src/dst are indices in local graph. src_map maps local -> unified.
                    # Check bounds (paranoia)
                    if src.max() >= len(src_map) or dst.max() >= len(dst_map):
                        print(f"WARNING: Edge indices exceed node count for {etype}. Clipping or dropping.")
                        # For safety, we can mask them out
                        valid_mask = (src < len(src_map)) & (dst < len(dst_map))
                        src = src[valid_mask]
                        dst = dst[valid_mask]
                        
                        if hasattr(d[etype], "edge_attr"):
                             d_edge_attr = d[etype].edge_attr[valid_mask]
                        else:
                             d_edge_attr = None
                             
                        if hasattr(d[etype], "edge_time"):
                             d_edge_time = d[etype].edge_time[valid_mask]
                        else:
                             d_edge_time = None
                    else:
                        d_edge_attr = d[etype].edge_attr if hasattr(d[etype], "edge_attr") else None
                        d_edge_time = d[etype].edge_time if hasattr(d[etype], "edge_time") else None

                    new_src = src_map[src]
                    new_dst = dst_map[dst]
                    
                    # Filter edges where either endpoint was not mapped (e.g. -1)
                    mask = (new_src >= 0) & (new_dst >= 0)
                    
                    if mask.sum() > 0:
                        dt[etype].edge_index = torch.stack([new_src[mask], new_dst[mask]])
                        
                        # Copy edge attributes
                        if d_edge_attr is not None:
                            edge_attr = d_edge_attr
                            if etype == ("fund", "holds_stock", "stock") and edge_attr.numel() > 0:
                                mean_val = edge_attr.mean()
                                neg_mask = edge_attr <= 0
                                if neg_mask.any():
                                    edge_attr = edge_attr.clone()
                                    edge_attr[neg_mask] = mean_val
                            dt[etype].edge_attr = edge_attr[mask]
                            
                        # Add time information
                        if d_edge_time is not None:
                            dt[etype].edge_time = d_edge_time[mask]
                        else:
                            num_edges = dt[etype].edge_index.shape[1]
                            dt[etype].edge_time = th.zeros(num_edges, dtype=th.long)
                    else:
                        # All filtered out
                        dt[etype].edge_index = torch.empty((2, 0), dtype=torch.long)
                        if d_edge_attr is not None: dt[etype].edge_attr = torch.empty((0,), dtype=torch.float)
                        dt[etype].edge_time = torch.empty((0,), dtype=torch.long)
                else:
                     # No edges or missing nodes
                    dt[etype].edge_index = torch.empty((2, 0), dtype=torch.long)
                    # Try to infer attr shape if possible, else empty 1D
                    dt[etype].edge_attr = torch.empty((0,), dtype=torch.float)
                    dt[etype].edge_time = torch.empty((0,), dtype=torch.long)

        return dt

    def __iter__(self):
        """Make the dataset iterable for NAS framework compatibility."""
        return iter(self.datas)

    def to(self, device):
        self.time_dataset = move_to(self.time_dataset, device)


if __name__ == "__main__":
    time_window = 3
    shuffle = True
    test_full = False
    is_dynamic = False
    dataset = FundsUniDataset(
        time_window=time_window,
        shuffle=shuffle,
        test_full=test_full,
        is_dynamic=is_dynamic,
    )

    dataset.train_dataset
    dataset.dataset
    dataset.metadata
    dataset.eval_datas
    dataset.train_dataset
    dataset.val_dataset[1]
    dataset.train_dataset[0][1]

    dataset.dataset
