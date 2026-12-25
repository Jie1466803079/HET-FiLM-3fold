import os
import sys
import pickle
import types
from typing import List

import torch
from torch_geometric.data import HeteroData, Data
from torch_geometric.utils import negative_sampling


def _include_mgmt_company() -> bool:
    """Check INCLUDE_MGMT_COMPANY env var to decide whether to add mgmt_company nodes."""
    val = os.environ.get("INCLUDE_MGMT_COMPANY", "0").strip().lower()
    return val in ("1", "true", "yes", "y")


def _setup_stubs():
    """Mock torch_sparse/torch_geometric typing to unpickle safely."""
    class MockSparseTensor:
        def __init__(self, *args, **kwargs):
            pass
        def __getattr__(self, name):
            return None
    mock_torch_sparse = types.ModuleType('torch_sparse')
    mock_torch_sparse.SparseTensor = MockSparseTensor
    sys.modules.setdefault('torch_sparse', mock_torch_sparse)
    sys.modules.setdefault('torch_sparse.storage', mock_torch_sparse)
    sys.modules.setdefault('torch_sparse.tensor', mock_torch_sparse)

    mt = types.ModuleType('torch_geometric.typing')
    mt.OptTensor = type(None)
    mt.NodeType = str
    mt.EdgeType = tuple
    mt.QueryType = object
    sys.modules.setdefault('torch_geometric.typing', mt)

    class BaseStorage(dict):
        def __init__(self, _mapping=None, **kwargs):
            super().__init__()
            self._mapping = {}
            if _mapping:
                self._mapping.update(_mapping)
            self._mapping.update(kwargs)
        def __getattr__(self, k):
            if k in self._mapping:
                return self._mapping[k]
            raise AttributeError(k)
        def __setattr__(self, k, v):
            if k in {'_mapping','_parent'}:
                super().__setattr__(k, v)
            else:
                self._mapping[k] = v
        def __getstate__(self):
            return self.__dict__
        def __setstate__(self, state):
            self.__dict__.update(state)
    class NodeStorage(BaseStorage):
        pass
    class EdgeStorage(BaseStorage):
        pass
    storage_module = types.ModuleType('torch_geometric.data.storage')
    storage_module.BaseStorage = BaseStorage
    storage_module.NodeStorage = NodeStorage
    storage_module.EdgeStorage = EdgeStorage
    sys.modules.setdefault('torch_geometric.data.storage', storage_module)

    class BaseData:
        def __getstate__(self):
            return self.__dict__
        def __setstate__(self, state):
            self.__dict__.update(state)
    class HeteroDataStub(BaseData):
        def __getitem__(self, key):
            if isinstance(key, tuple):
                return self._edge_store_dict[key]
            if key in self._node_store_dict:
                return self._node_store_dict[key]
            return self._global_store[key]
        @property
        def node_types(self):
            try:
                return list(self._node_store_dict.keys())
            except Exception:
                return []
        @property
        def edge_types(self):
            try:
                return list(self._edge_store_dict.keys())
            except Exception:
                return []
    data_module = types.ModuleType('torch_geometric.data.data')
    data_module.BaseData = BaseData
    sys.modules.setdefault('torch_geometric.data.data', data_module)
    hetero_module = types.ModuleType('torch_geometric.data.hetero_data')
    hetero_module.HeteroData = HeteroDataStub
    sys.modules.setdefault('torch_geometric.data.hetero_data', hetero_module)
    pkg = types.ModuleType('torch_geometric.data')
    pkg.BaseData = BaseData
    pkg.Data = BaseData
    pkg.HeteroData = HeteroDataStub
    sys.modules.setdefault('torch_geometric.data', pkg)

    for mod in ['torch_geometric.data.graph_store','torch_geometric.data.feature_store']:
        m = types.ModuleType(mod)
        for cls_name in ['GraphStore','FeatureStore','EdgeAttr','NodeAttr','TensorAttr']:
            m.__dict__[cls_name] = type(cls_name, (), {})
        sys.modules.setdefault(mod, m)


class FundsEdgeWeightDataset:
    """
    Minimal dataset for fund->stock edge link/weight prediction.
    Scales weights by 100 (percentage points); negatives are zeroed and masked.
    """
    def __init__(
        self,
        time_window: int = 5,
        neg_sampling_ratio: float = 1.0,
        seed: int = 0,
        weight_mode: str = None,
        val_horizon: int = 1,
        test_horizon: int = 1,
    ):
        torch.manual_seed(seed)
        _setup_stubs()

        path = os.environ.get(
            "FUNDS_GRAPH_PKL",
            "data/graph_data.pkl",
        )
        with open(path, "rb") as f:
            graphs = pickle.load(f)

        self.keys = sorted(graphs.keys())
        self.graphs = graphs
        self.time_window = time_window
        self.neg_sampling_ratio = neg_sampling_ratio
        self.weight_mode = (weight_mode or os.environ.get("EDGE_WEIGHT_MODE", "percent")).lower()
        # Allow overriding horizons via env for quick experimentation
        self.val_horizon = max(1, int(os.environ.get("VAL_HORIZON", val_horizon)))
        self.test_horizon = max(1, int(os.environ.get("TEST_HORIZON", test_horizon)))
        self._include_mgmt = _include_mgmt_company()
        node_types = ['fund', 'stock']
        edge_types = [('fund','holds_stock','stock'), ('stock','rev_holds_stock','fund')]
        if self._include_mgmt:
            node_types.append('mgmt_company')
            edge_types.append(('fund', 'by_company', 'mgmt_company'))
            edge_types.append(('mgmt_company', 'rev_by_company', 'fund'))
        self.metadata = (node_types, edge_types)

        unified = self._collect_unified_ids()
        datas = [self._select_snapshot(graphs[k], unified, snapshot_idx=i) for i, k in enumerate(self.keys)]
        _lifetime_new = os.environ.get("NEW_EDGE_LIFETIME", "0") == "1"
        _strict_new = os.environ.get("NEW_EDGE_STRICT", "0") == "1"
        queries = [
            self._make_edge_query(
                datas[i],
                datas[i - 1] if i > 0 else None,
                support_graphs=(
                    datas[0:i] if _lifetime_new
                    else (datas[max(0, i - time_window):i] if _strict_new else None)
                ),
            )
            for i in range(len(datas))
        ]



        maxt = len(datas)
        # Gap-based splitting (matches HTHGN/FundsDataset split logic)
        # Gaps prevent information leakage from support windows near split boundaries
        split_gap = int(os.environ.get("SPLIT_GAP", "0"))

        if split_gap > 0:
            # HTHGN-style split with gaps between train/val and val/test
            # Allow explicit val/test sizes via env vars (override percentage-based defaults)
            explicit_val = os.environ.get("VAL_QUARTERS")
            explicit_test = os.environ.get("TEST_QUARTERS")
            if explicit_val and explicit_test:
                min_val_len = int(explicit_val)
                min_test_len = int(explicit_test)
            else:
                min_val_pct = 0.10
                min_test_pct = 0.10
                min_val_len = max(2, int(maxt * min_val_pct))
                min_test_len = max(3, int(maxt * min_test_pct))

            # Default: test window ends at the last quarter. For temporal
            # cross-validation (3-fold protocol, 2026-10-30 user decision), pass
            # TEST_END_Q=<quarter_index> to anchor the test window elsewhere so
            # that fold-{1,2,3} can slide along the timeline without touching
            # existing single-fold runs.
            _env_test_end = os.environ.get("TEST_END_Q")
            if _env_test_end is not None and _env_test_end != "":
                test_end = int(_env_test_end)
                if test_end >= maxt:
                    print(f"Warning: TEST_END_Q={test_end} >= maxt={maxt}; clamping to maxt-1")
                    test_end = maxt - 1
            else:
                test_end = maxt - 1
            gap1 = split_gap
            gap2 = split_gap

            # Check total overhead; reduce gaps if sequence too short
            if gap1 + gap2 + min_val_len + min_test_len + time_window > test_end + 1:
                print("Warning: Reducing split gaps due to short sequence")
                gap1 = gap2 = 1

            test_start = max(time_window, test_end - min_test_len + 1)
            test_indices = list(range(test_start, test_end + 1))

            val_end = test_start - gap2 - 1
            val_start = max(time_window, val_end - min_val_len + 1)
            val_indices = list(range(val_start, val_end + 1)) if val_end >= val_start else []

            train_end = val_start - gap1 - 1
            if train_end < time_window:
                train_end = time_window
            train_indices = list(range(time_window, train_end + 1)) if train_end >= time_window else []

            print(f"SPLIT (gap={split_gap}): Train [{time_window}..{train_end}] | GAP({gap1}) | Val [{val_start}..{val_end}] | GAP({gap2}) | Test [{test_start}..{test_end}]")
            print(f"Split Sizes: Train={len(train_indices)}, Val={len(val_indices)}, Test={len(test_indices)}")
        else:
            # Original contiguous split (no gaps)
            test_start = max(time_window, maxt - self.test_horizon)
            test_indices = list(range(test_start, maxt))
            val_end = test_start - 1
            val_start = max(time_window, val_end - self.val_horizon + 1)
            if val_start < time_window:
                val_start = time_window
            val_indices = list(range(val_start, val_end + 1)) if val_end >= val_start else []
            train_end = val_start - 1
            train_indices = list(range(time_window, train_end + 1)) if train_end >= time_window else []

        # ── Split-safe node feature scaling ────────────────────────────────────
        # Fund features are raw (scales differ by orders of magnitude).
        # Stock features are already z-scored in the pickle.
        # Fit scaling on training snapshots only to avoid leakage.
        use_feat_scaling = os.environ.get(
            "SPLIT_SAFE_FEATURE_SCALING", "1"
        ).strip().lower() in ("1", "true", "yes", "y")
        if use_feat_scaling and len(train_indices) > 0:
            self._scale_node_features(datas, train_indices)

        def merge_window(end):
            start = max(0, end - time_window)
            return self._time_merge(datas[start:end])

        self.train_dataset = [ (merge_window(k), queries[k]) for k in train_indices ]
        self.val_dataset = [ (merge_window(k), queries[k]) for k in val_indices ]
        self.test_dataset = [ (merge_window(k), queries[k]) for k in test_indices ]

        # Collect node IDs seen during training (for seen/unseen evaluation split)
        train_fund_ids = set()
        train_stock_ids = set()
        for support_list, query in self.train_dataset:
            # From support graphs
            for snap in support_list:
                etype = ('fund', 'holds_stock', 'stock')
                if etype in snap.edge_types:
                    se = snap[etype].edge_index
                    train_fund_ids.update(se[0].tolist())
                    train_stock_ids.update(se[1].tolist())
            # From query positive edges
            pos_mask = query.edge_label > 0
            if pos_mask.any():
                pos_ei = query.edge_label_index[:, pos_mask]
                train_fund_ids.update(pos_ei[0].tolist())
                train_stock_ids.update(pos_ei[1].tolist())
        self.train_seen_nodes = {
            'fund': train_fund_ids,
            'stock': train_stock_ids,
        }

        # Standardize log targets (z-score) to stabilize regression if using log market value
        self.weight_mean = None
        self.weight_std = None
        use_nostd = os.environ.get("USE_NOSTD_DATASET", "0").strip().lower() in ("1", "true", "yes")
        if not use_nostd and self.weight_mode in {"market_value_log", "market_value"}:
            all_train_pos = []
            for _, q in self.train_dataset:
                if hasattr(q, "edge_weight"):
                    mask = q.edge_label > 0
                    if mask.any():
                        all_train_pos.append(q.edge_weight[mask])
            if all_train_pos:
                pos_cat = torch.cat(all_train_pos)
                self.weight_mean = pos_cat.mean()
                self.weight_std = pos_cat.std().clamp(min=1e-6)

            def _normalize_pairs(pairs):
                if self.weight_mean is None:
                    return pairs
                norm_pairs = []
                for support, q in pairs:
                    qn = q.clone()
                    mask = qn.edge_label > 0
                    if mask.any():
                        qn.edge_weight = qn.edge_weight.clone()
                        qn.edge_weight[mask] = (qn.edge_weight[mask] - self.weight_mean) / self.weight_std
                        if hasattr(qn, "edge_prev_weight"):
                            qn.edge_prev_weight = qn.edge_prev_weight.clone()
                            qn.edge_prev_weight[mask] = (qn.edge_prev_weight[mask] - self.weight_mean) / self.weight_std
                    norm_pairs.append((support, qn))
                return norm_pairs

            self.train_dataset = _normalize_pairs(self.train_dataset)
            self.val_dataset = _normalize_pairs(self.val_dataset)
            self.test_dataset = _normalize_pairs(self.test_dataset)

    # ── Node feature scaling ─────────────────────────────────────────────────
    @staticmethod
    def _scale_node_features(datas, train_indices):
        """Two-pass per-column scaling fitted on training snapshots only.

        Pass 1 — Outlier suppression (heavy-tailed columns only):
          Detect high kurtosis + outlier rate → winsorize at 1st/99th pct.
        Pass 2 — Z-score on (possibly winsorized) training data:
          Always (mean, std) so every column ends up mean≈0, std≈1.

        Zero-padded rows (absent nodes) are left untouched.
        """
        scale_types = ['fund']  # stock already z-scored; mgmt_company is random noise
        # Pickle's stock z-score uses full-panel μ/σ (leak). Re-z-scoring on train
        # snapshots cancels the global stats exactly: (z - μ_train(z))/σ_train(z) ≡
        # (x_raw - μ_train,raw)/σ_train,raw. Opt-in to keep baseline runs byte-identical.
        if os.environ.get("SPLIT_SAFE_STOCK_SCALING", "0").strip().lower() in ("1", "true", "yes", "y"):
            scale_types.append('stock')
        for ntype in scale_types:
            # Gather training features, excluding zero-padded (absent) rows
            parts = []
            for idx in train_indices:
                d = datas[idx]
                if ntype not in d.node_types:
                    continue
                x = d[ntype].x
                if x.dim() != 2 or x.size(0) == 0:
                    continue
                present = x.abs().sum(dim=1) > 0
                if present.any():
                    parts.append(x[present])
            if not parts:
                continue
            train_x = torch.cat(parts, dim=0)  # (N_train_total, F)
            num_cols = train_x.size(1)

            # --- Pass 1: detect columns that need winsorization ---
            kurt_thresh = float(os.environ.get("AUTO_KURT_WINS", "5.0"))
            outlier_thresh = float(os.environ.get("AUTO_OUTLIER_WINS", "0.10"))
            pct_low = float(os.environ.get("WINSORIZE_PCT_LOW", "1.0"))
            pct_high = float(os.environ.get("WINSORIZE_PCT_HIGH", "99.0"))

            wins_flags = torch.zeros(num_cols, dtype=torch.bool)
            q_low = torch.zeros(num_cols)
            q_high = torch.zeros(num_cols)

            for j in range(num_cols):
                v = train_x[:, j]
                q1 = torch.quantile(v, 0.25)
                q3 = torch.quantile(v, 0.75)
                iqr = torch.clamp(q3 - q1, min=1e-12)
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                out_rate = ((v < lo) | (v > hi)).float().mean().item()
                mu = v.mean()
                sd = torch.clamp(v.std(unbiased=False), min=1e-12)
                kurt_excess = ((v - mu) / sd).pow(4).mean().item() - 3.0

                if kurt_excess >= kurt_thresh and out_rate >= outlier_thresh:
                    wins_flags[j] = True
                q_low[j] = torch.quantile(v, pct_low / 100.0)
                q_high[j] = torch.quantile(v, pct_high / 100.0)

            # Winsorize training copy before computing z-score stats
            Xw = train_x.clone()
            for j in range(num_cols):
                if wins_flags[j]:
                    Xw[:, j] = torch.clamp(Xw[:, j], min=q_low[j], max=q_high[j])

            # --- Pass 2: z-score on (winsorized) training data ---
            centers = Xw.mean(dim=0)
            scales = Xw.std(dim=0, unbiased=False)
            scales = scales.clamp(min=1e-8)

            # Log
            tags = []
            for j in range(num_cols):
                tag = f"col{j}:wins+zscore" if wins_flags[j] else f"col{j}:zscore"
                tags.append(f"{tag}(c={centers[j]:.4f},s={scales[j]:.4f})")
            print(f"[FEAT SCALE] {ntype}: {train_x.shape[0]} rows, {num_cols} cols")
            print(f"[FEAT SCALE]   {', '.join(tags)}")

            # Apply to all snapshots
            for d in datas:
                if ntype not in d.node_types:
                    continue
                x = d[ntype].x
                if x.dim() != 2 or x.size(0) == 0:
                    continue
                present = x.abs().sum(dim=1) > 0
                x_new = x.clone()
                xp = x[present]
                for j in range(num_cols):
                    if wins_flags[j]:
                        xp[:, j] = torch.clamp(xp[:, j], min=q_low[j], max=q_high[j])
                x_new[present] = (xp - centers) / scales
                d[ntype].x = x_new

    def _collect_unified_ids(self):
        unified = {}
        collect_types = ['fund', 'stock']
        if self._include_mgmt:
            collect_types.append('mgmt_company')
        for ntype in collect_types:
            ids = set()
            for k in self.keys:
                g = self.graphs[k]
                if ntype in g.node_types:
                    if 'id_idx' in g[ntype].keys():
                        ids.update(g[ntype]['id_idx'].tolist())
                    else:
                        ids.update(range(g[ntype].num_nodes))
            if not ids:
                ids = {0}
            unified[ntype] = sorted(list(ids))
        return unified

    def _select_snapshot(self, g, unified_ids, snapshot_idx=0):
        dt = HeteroData()
        keep_node_types = ['fund', 'stock']
        if self._include_mgmt:
            keep_node_types.append('mgmt_company')

        # Build local-to-unified index mapping for each node type so that
        # edge indices are in the same coordinate system as the unified
        # feature matrix.
        local_to_unified = {}
        for ntype in keep_node_types:
            if ntype in g.node_types:
                if 'id_idx' in g[ntype].keys():
                    id_arr = g[ntype]['id_idx']
                else:
                    id_arr = torch.arange(g[ntype].num_nodes)
                feat = g[ntype].x
                feat_dim = feat.shape[1]
                max_nodes = len(unified_ids[ntype])
                x_unified = torch.zeros(max_nodes, feat_dim)
                id_to_row = {v: i for i, v in enumerate(unified_ids[ntype])}
                mapping = torch.zeros(g[ntype].num_nodes, dtype=torch.long)
                for row, gid in enumerate(id_arr.tolist()):
                    idx = id_to_row.get(gid)
                    if idx is not None:
                        x_unified[idx] = feat[row]
                        mapping[row] = idx
                local_to_unified[ntype] = mapping
                dt[ntype].x = x_unified
                dt[ntype].num_nodes = max_nodes
            else:
                max_nodes = len(unified_ids[ntype])
                dt[ntype].x = torch.zeros(max_nodes, 1)
                dt[ntype].num_nodes = max_nodes

        etype = ('fund', 'holds_stock', 'stock')
        if etype in g.edge_types:
            ei = g[etype].edge_index
            # Remap edge indices from local to unified coordinates
            ei_unified = torch.stack([
                local_to_unified['fund'][ei[0]],
                local_to_unified['stock'][ei[1]],
            ])
            dt[etype].edge_index = ei_unified
            if hasattr(g[etype], 'edge_attr'):
                dt[etype].edge_attr = g[etype].edge_attr
            if hasattr(g[etype], 'market_val'):
                dt[etype].market_val = g[etype].market_val
            # Assign snapshot index as edge_time so RTE can differentiate snapshots
            dt[etype].edge_time = torch.full((ei_unified.size(1),), snapshot_idx, dtype=torch.long)
        dt[('stock', 'rev_holds_stock', 'fund')].edge_index = dt[etype].edge_index.flip(0)
        if hasattr(dt[etype], 'edge_attr') and dt[etype].edge_attr is not None:
            dt[('stock', 'rev_holds_stock', 'fund')].edge_attr = dt[etype].edge_attr
        dt[('stock','rev_holds_stock','fund')].edge_time = torch.full(
            (dt[('stock','rev_holds_stock','fund')].edge_index.size(1),), snapshot_idx, dtype=torch.long
        )

        # Add mgmt_company edges (by_company + synthetic reverse)
        if self._include_mgmt:
            mc_etype = ('fund', 'by_company', 'mgmt_company')
            if mc_etype in g.edge_types:
                mc_ei = g[mc_etype].edge_index
                mc_ei_unified = torch.stack([
                    local_to_unified['fund'][mc_ei[0]],
                    local_to_unified['mgmt_company'][mc_ei[1]],
                ])
                dt[mc_etype].edge_index = mc_ei_unified
                dt[mc_etype].edge_time = torch.full((mc_ei_unified.size(1),), snapshot_idx, dtype=torch.long)
                rev_mc_etype = ('mgmt_company', 'rev_by_company', 'fund')
                dt[rev_mc_etype].edge_index = mc_ei_unified.flip(0)
                dt[rev_mc_etype].edge_time = torch.full((mc_ei_unified.size(1),), snapshot_idx, dtype=torch.long)

        # ── Fund portfolio features (opt-in) ─────────────────────────────────
        if os.environ.get("FUND_PORTFOLIO_FEATURES", "0") == "1":
            etype_fs = ('fund', 'holds_stock', 'stock')
            if etype_fs in dt.edge_types and hasattr(dt[etype_fs], 'edge_attr'):
                ei_fs = dt[etype_fs].edge_index
                ea_fs = dt[etype_fs].edge_attr.float()
                n_funds = dt['fund'].num_nodes
                stats = torch.zeros(n_funds, 5)  # median, mean, log_n, std, total
                for f in ei_fs[0].unique().tolist():
                    mask = ei_fs[0] == f
                    ws = ea_fs[mask]
                    stats[f, 0] = ws.median()
                    stats[f, 1] = ws.mean()
                    stats[f, 2] = torch.log1p(torch.tensor(float(mask.sum())))
                    stats[f, 3] = ws.std() if mask.sum() > 1 else 0.0
                    stats[f, 4] = ws.sum()
                dt['fund'].x = torch.cat([dt['fund'].x, stats], dim=1)

        return dt

    def _edge_weight_from_percent(self, edge_attr: torch.Tensor, fund_idx: torch.Tensor, fund_x: torch.Tensor, market_val: torch.Tensor = None):
        """
        Convert stored %TNA weights to desired scale.
        - percent / percent_raw: use raw percentage in [0, 1] (no extra *100)
        - market_value: use direct market_val from CRSP (if available), otherwise calculate from TNA * (%TNA / 100)
        """
        mode = self.weight_mode
        if mode not in {"market_value", "market_value_log", "percent", "percent_raw"}:
            # Default to plain percent target in [0, 1]
            return edge_attr

        # Pure percent targets do not depend on TNA
        if mode in {"percent", "percent_raw"}:
            return edge_attr

        # For market_value modes: use direct market_val from CRSP if available
        if mode in {"market_value", "market_value_log"} and market_val is not None:
            mv = market_val.float()
            if mode == "market_value_log":
                return torch.log1p(mv.clamp(min=0))
            return mv

        # Fallback: calculate from TNA if available
        if fund_x is None or fund_x.dim() < 2 or fund_x.size(1) < 3:
            base = edge_attr * 100.0
            return torch.log1p(base.clamp(min=0)) if mode == "market_value_log" else base
        tna = fund_x[fund_idx, 2]  # column 2: tna_latest_w
        mv = (edge_attr / 100.0) * tna
        if mode == "market_value_log":
            return torch.log1p(mv.clamp(min=0))
        return mv

    def _make_edge_query(self, graph, prev_graph=None, support_graphs=None):
        etype = ('fund', 'holds_stock', 'stock')
        edge_index = graph[etype].edge_index
        num_pos = edge_index.size(1)
        num_neg = max(1, int(num_pos * self.neg_sampling_ratio))

        # CasMLN-style compact negative sampling: remap to [0, N_present)
        # so negatives are only sampled among nodes actually present in this
        # snapshot, preventing trivially distinguishable negatives from absent
        # node indices.
        fund_ids_present = edge_index[0].unique()
        stock_ids_present = edge_index[1].unique()
        # Build unified->compact and compact->unified mappings
        fund_u2c = torch.full((graph['fund'].num_nodes,), -1, dtype=torch.long)
        fund_u2c[fund_ids_present] = torch.arange(fund_ids_present.size(0))
        stock_u2c = torch.full((graph['stock'].num_nodes,), -1, dtype=torch.long)
        stock_u2c[stock_ids_present] = torch.arange(stock_ids_present.size(0))
        # Remap positive edges to compact space
        compact_edge_index = torch.stack([
            fund_u2c[edge_index[0]],
            stock_u2c[edge_index[1]],
        ])
        neg_compact = negative_sampling(
            compact_edge_index,
            num_nodes=(fund_ids_present.size(0), stock_ids_present.size(0)),
            num_neg_samples=num_neg,
            method='sparse',
        )
        # Map negatives back to unified coordinates
        neg_edge_index = torch.stack([
            fund_ids_present[neg_compact[0]],
            stock_ids_present[neg_compact[1]],
        ])

        edge_label_index = torch.cat([edge_index, neg_edge_index], dim=1)
        edge_label = torch.cat([
            torch.ones(num_pos, dtype=torch.float),
            torch.zeros(num_neg, dtype=torch.float)
        ])

        fund_x = graph['fund'].x if hasattr(graph['fund'], 'x') else None
        market_val = graph[etype].market_val if hasattr(graph[etype], 'market_val') else None
        if 'edge_attr' in graph[etype]:
            pos_w = self._edge_weight_from_percent(graph[etype].edge_attr.float(), edge_index[0], fund_x, market_val)
        else:
            pos_w = torch.ones(num_pos, dtype=torch.float)
        edge_weight = torch.cat([pos_w.view(-1), torch.zeros(num_neg, dtype=torch.float)])

        prev_set = set()
        prev_w_map = {}
        # When NEW_EDGE_STRICT=1, check against ALL support snapshots for edge_continue
        if support_graphs is not None:
            for sg in support_graphs:
                if etype in sg.edge_types:
                    se = sg[etype].edge_index
                    prev_set.update((int(s), int(d)) for s, d in zip(se[0].tolist(), se[1].tolist()))
        elif prev_graph is not None and etype in prev_graph.edge_types:
            pe = prev_graph[etype].edge_index
            prev_set = set((int(s), int(d)) for s, d in zip(pe[0].tolist(), pe[1].tolist()))
        if prev_graph is not None and etype in prev_graph.edge_types:
            pe = prev_graph[etype].edge_index
            if hasattr(prev_graph[etype], 'edge_attr'):
                prev_fund_x = prev_graph['fund'].x if hasattr(prev_graph['fund'], 'x') else None
                prev_market_val = prev_graph[etype].market_val if hasattr(prev_graph[etype], 'market_val') else None
                prev_weights = prev_graph[etype].edge_attr.float()
                # compute prev weight in desired mode
                prev_vals = self._edge_weight_from_percent(prev_weights, pe[0], prev_fund_x, prev_market_val)
                for (s, d), w in zip(zip(pe[0].tolist(), pe[1].tolist()), prev_vals.tolist()):
                    prev_w_map[(int(s), int(d))] = float(w)
        cont_flags = []
        cont_prev_w = []
        for s, d in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            key = (s, d)
            cont_flags.append(1.0 if key in prev_set else 0.0)
            cont_prev_w.append(prev_w_map.get(key, 0.0))
        cont_flags.extend([0.0] * num_neg)
        cont_prev_w.extend([0.0] * num_neg)

        query = Data()
        query.edge_label_index = edge_label_index
        query.edge_label = edge_label
        query.edge_weight = edge_weight
        query.edge_continue = torch.tensor(cont_flags, dtype=torch.float)
        query.edge_prev_weight = torch.tensor(cont_prev_w, dtype=torch.float)

        # ── Per-edge fund baseline for residual prediction (opt-in) ───────
        if os.environ.get("RESIDUAL_PRED", "0") == "1" and prev_graph is not None:
            pe = prev_graph[etype].edge_index
            pa = prev_graph[etype].edge_attr.float() if hasattr(prev_graph[etype], 'edge_attr') else None
            fund_medians = {}
            if pa is not None:
                for f in pe[0].unique().tolist():
                    mask = pe[0] == f
                    fund_medians[f] = pa[mask].median().item()
            global_median = pa.median().item() if pa is not None and pa.numel() > 0 else 0.0

            baseline = []
            for idx, (s, d) in enumerate(zip(edge_label_index[0].tolist(), edge_label_index[1].tolist())):
                if idx < num_pos:
                    baseline.append(fund_medians.get(s, global_median))
                else:
                    baseline.append(0.0)
            query.edge_fund_baseline = torch.tensor(baseline, dtype=torch.float)

        return query

    def _time_merge(self, graphs: List[HeteroData]):
        return list(graphs)
