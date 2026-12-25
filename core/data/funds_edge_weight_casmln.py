"""CasMLN-literal protocol variant of FundsEdgeWeightDataset.

This subclass mirrors CasMLN's reference implementation in
`cmln/data/ecomm.py` and `cmln/data/utils.py` as faithfully as the
underlying schema allows.

Differences from the parent (FundsEdgeWeightDataset):

  1. Progressive training-period accumulator over snapshots [0..last_train_q),
     matching CasMLN's `train_nodes0`/`train_nodes1` over `range(train_idx)`.

  2. **Filter only the query** (positives + sampled negatives), NOT the
     snapshot graph. Mirrors CasMLN's filtering of `eval_datas` while
     leaving `datas` (used for message passing) untouched.

  3. Negatives are sampled from the unique source/destination nodes that
     remain in the FILTERED query positives — matches `hetero_linksplit`.

  4. **Per-epoch negative resampling** for training. `train_dataset` is a
     property that re-samples every time it's accessed. Mirrors CasMLN's
     `train_dataset.shift_negetive_sample` pattern (cmln/data/ecomm.py
     lines around `shift_negetive_sample`). Val/test queries are sampled
     once at construction and stay fixed for reproducible evaluation.

  5. **Train query shuffling.** `train_dataset` shuffles the (support, query)
     pairs each epoch via `random.shuffle`. Mirrors CasMLN's `shuffle=True`.

  6. **Two-stage seeding.** Seed is set both before pre-processing and again
     before the train/val/test split, matching CasMLN's two `setup_seed(seed)`
     calls in `EcommUniDataset.__init__`.

The user's domain-specific additions (SPLIT_GAP, SPLIT_SAFE_FEATURE_SCALING,
NEW_EDGE_STRICT, weight_mode, fund-stock-mgmt heterogeneous graph) are
preserved unchanged.
"""

import os
import pickle
import random

import torch
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling

from core.data.funds_edge_weight import (
    FundsEdgeWeightDataset,
    _setup_stubs,
    _include_mgmt_company,
)


def _seed_all(seed: int):
    """Faithful port of CasMLN's `cmln.utils.setup_seed` (lines 184-198).

    Includes cuDNN determinism flags that affect GPU convolution
    reproducibility — these matter for byte-identical reproduction across
    reruns on the same hardware.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FundsEdgeWeightDatasetCasMLN(FundsEdgeWeightDataset):
    """CasMLN-literal: query-side filtering + per-epoch resampling + shuffling."""

    def __init__(
        self,
        time_window: int = 5,
        neg_sampling_ratio: float = 1.0,
        seed: int = 0,
        weight_mode: str = None,
        val_horizon: int = 1,
        test_horizon: int = 1,
    ):
        # ── Stage 1 seed (CasMLN's "preprocess" seed) ─────────────────────────
        _seed_all(seed)
        _setup_stubs()

        path = os.environ.get("FUNDS_GRAPH_PKL", "data/graph_data.pkl")
        with open(path, "rb") as f:
            graphs = pickle.load(f)

        self.keys = sorted(graphs.keys())
        self.graphs = graphs
        self.time_window = time_window
        self.neg_sampling_ratio = neg_sampling_ratio
        self.weight_mode = (weight_mode or os.environ.get("EDGE_WEIGHT_MODE", "percent")).lower()
        self.val_horizon = max(1, int(os.environ.get("VAL_HORIZON", val_horizon)))
        self.test_horizon = max(1, int(os.environ.get("TEST_HORIZON", test_horizon)))
        self._include_mgmt = _include_mgmt_company()

        node_types = ['fund', 'stock']
        edge_types = [('fund', 'holds_stock', 'stock'), ('stock', 'rev_holds_stock', 'fund')]
        if self._include_mgmt:
            node_types.append('mgmt_company')
            edge_types.append(('fund', 'by_company', 'mgmt_company'))
            edge_types.append(('mgmt_company', 'rev_by_company', 'fund'))
        self.metadata = (node_types, edge_types)

        unified = self._collect_unified_ids()
        datas = [self._select_snapshot(graphs[k], unified, snapshot_idx=i)
                 for i, k in enumerate(self.keys)]
        _lifetime_new = os.environ.get("NEW_EDGE_LIFETIME", "0") == "1"
        _strict_new = os.environ.get("NEW_EDGE_STRICT", "0") == "1"

        # ── Per-snapshot active node sets in UNIFIED ROW space ────────────────
        # Used by the EXHAUSTIVE_TEST=1 branch in _make_edge_query to build
        # the dense per-Q (fund × stock) cartesian-product query. We capture
        # every fund/stock node REGISTERED in raw graphs[Q] (not just those
        # appearing as edge endpoints) so the dense universe matches the
        # academic-baseline universe (Sias / Lou / Herd are computed over
        # the full per-Q institutional fund set).
        #
        # CRITICAL — coordinate space note:
        #   raw `id_idx` values can be sparse (e.g. stock id_idx ∈ [0, 10213]
        #   but only 9743 unique). The encoder/decoder operate in unified-row
        #   space (= position in sorted unique id_idx list), and edges in
        #   `datas[i]` are already remapped to rows by `_select_snapshot`.
        #   The NPZ output stores rows as `fund_idx`/`stock_idx`; PID code
        #   re-maps row → raw via `unified_stock_ids[row]`. So we MUST store
        #   rows here, never raw id_idx, or the cartesian product will index
        #   the wrong stocks.
        id_to_row = {
            ntype: {v: i for i, v in enumerate(unified[ntype])}
            for ntype in unified
        }
        self._unified_ids = unified
        self._id_to_row = id_to_row
        per_snap_funds = []
        per_snap_stocks = []
        for k in self.keys:
            g_raw = graphs[k]
            if 'fund' in g_raw.node_types and 'id_idx' in g_raw['fund'].keys():
                f_rows = set(
                    id_to_row['fund'][int(x)]
                    for x in g_raw['fund']['id_idx'].tolist()
                    if int(x) in id_to_row['fund']
                )
            elif 'fund' in g_raw.node_types:
                f_rows = set(range(min(g_raw['fund'].num_nodes,
                                        len(unified.get('fund', [])))))
            else:
                f_rows = set()
            if 'stock' in g_raw.node_types and 'id_idx' in g_raw['stock'].keys():
                s_rows = set(
                    id_to_row['stock'][int(x)]
                    for x in g_raw['stock']['id_idx'].tolist()
                    if int(x) in id_to_row['stock']
                )
            elif 'stock' in g_raw.node_types:
                s_rows = set(range(min(g_raw['stock'].num_nodes,
                                        len(unified.get('stock', [])))))
            else:
                s_rows = set()
            per_snap_funds.append(f_rows)
            per_snap_stocks.append(s_rows)
        self._per_snap_funds = per_snap_funds
        self._per_snap_stocks = per_snap_stocks

        # ── Splits ────────────────────────────────────────────────────────────
        maxt = len(datas)
        split_gap = int(os.environ.get("SPLIT_GAP", "0"))
        if split_gap > 0:
            explicit_val = os.environ.get("VAL_QUARTERS")
            explicit_test = os.environ.get("TEST_QUARTERS")
            if explicit_val and explicit_test:
                min_val_len = int(explicit_val)
                min_test_len = int(explicit_test)
            else:
                min_val_len = max(2, int(maxt * 0.10))
                min_test_len = max(3, int(maxt * 0.10))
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
            gap1 = gap2 = split_gap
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
            print(f"SPLIT (gap={split_gap}): Train [{time_window}..{train_end}] | "
                  f"GAP({gap1}) | Val [{val_start}..{val_end}] | "
                  f"GAP({gap2}) | Test [{test_start}..{test_end}]")
            print(f"Split Sizes: Train={len(train_indices)}, "
                  f"Val={len(val_indices)}, Test={len(test_indices)}")
        else:
            test_start = max(time_window, maxt - self.test_horizon)
            test_indices = list(range(test_start, maxt))
            val_end = test_start - 1
            val_start = max(time_window, val_end - self.val_horizon + 1)
            if val_start < time_window:
                val_start = time_window
            val_indices = list(range(val_start, val_end + 1)) if val_end >= val_start else []
            train_end = val_start - 1
            train_indices = list(range(time_window, train_end + 1)) if train_end >= time_window else []

        # ── Stage 2 seed (CasMLN's "splitting" seed) ──────────────────────────
        _seed_all(seed)

        # ── Progressive accumulator (CasMLN-literal: range(train_idx)) ────────
        etype = ('fund', 'holds_stock', 'stock')
        last_train_q = train_indices[-1] if train_indices else (time_window - 1)
        train_set_q = set(train_indices)

        accum_funds = [set()]
        accum_stocks = [set()]
        for i in range(maxt):
            f_i = set(accum_funds[-1])
            s_i = set(accum_stocks[-1])
            # CasMLN-literal: iterate range(train_idx), strictly excluding boundary.
            if i < last_train_q and etype in datas[i].edge_types:
                ei = datas[i][etype].edge_index
                f_i.update(ei[0].tolist())
                s_i.update(ei[1].tolist())
            accum_funds.append(f_i)
            accum_stocks.append(s_i)
        final_train_funds = accum_funds[last_train_q]
        final_train_stocks = accum_stocks[last_train_q]
        print(f"[CasMLN-literal] training-period universe: "
              f"{len(final_train_funds)} funds, {len(final_train_stocks)} stocks")

        # ── Feature scaling on training snapshots only (parent behavior) ──────
        use_feat_scaling = os.environ.get(
            "SPLIT_SAFE_FEATURE_SCALING", "1"
        ).strip().lower() in ("1", "true", "yes", "y")
        if use_feat_scaling and len(train_indices) > 0:
            self._scale_node_features(datas, train_indices)

        # === SimTeG fund-feature injection (Task 8) ===
        # Gated by SIMTEG_NODE_FEATURES env var ("none"/unset → baseline unchanged).
        # Reads embeddings from SIMTEG_H5_PATH; applies replace OR concat to fund.x only.
        # mgmt_company / stock features are untouched (preserves 3-node-type graph).
        _simteg_mode = os.environ.get("SIMTEG_NODE_FEATURES", "none")
        if _simteg_mode in ("replace", "concat"):
            from core.data.simteg_features import SimTeGFundFeatures
            _h5 = os.environ.get(
                "SIMTEG_H5_PATH",
                "/srv/scratch/dbgcse/jieliu/mutual_fund_prediction/"
                "sec_filings_project/embeddings_simteg/"
                "prospectus_embeddings_simteg.h5",
            )
            _sf = SimTeGFundFeatures(h5_path=_h5, mode=_simteg_mode)
            # _select_snapshot strips id_idx, but row order of dt['fund'].x
            # matches self._unified_ids['fund'] by construction. Use that.
            _fund_ids_unified = torch.tensor(
                [int(x) for x in self._unified_ids.get('fund', [])],
                dtype=torch.long,
            )
            for _t, _d in enumerate(datas):
                if 'fund' in _d.node_types and _fund_ids_unified.numel() > 0:
                    _d['fund'].x = _sf.apply(
                        fund_x=_d['fund'].x,
                        fund_id_idx=_fund_ids_unified,
                        quarter_idx=_t,
                    )
            print(f"[SimTeG] applied {_simteg_mode} to {len(datas)} snapshots — "
                  f"fund dim now {datas[0]['fund'].x.shape[-1]}", flush=True)

        # ── Stash all state needed by the train_dataset property ──────────────
        self._datas = datas
        self._etype = etype
        self._strict_new = _strict_new
        self._lifetime_new = _lifetime_new
        self._train_indices = train_indices
        self._val_indices = val_indices
        self._test_indices = test_indices
        self._train_set_q = train_set_q
        # Exhaustive cartesian-product queries fire only on val/test snapshots
        # (NOT burn-in / gap / train). See _make_edge_query for the dispatch.
        self._val_test_set_q = set(val_indices) | set(test_indices)
        self._accum_funds = accum_funds
        self._accum_stocks = accum_stocks
        self._final_train_funds = final_train_funds
        self._final_train_stocks = final_train_stocks
        self._shuffle_train = True

        # ── Initial sample of all queries — used for fixed val/test datasets,
        #    weight standardization, and train_seen_nodes. ────────────────────
        initial_queries = self._build_queries_for_indices(range(maxt))

        # ── Fixed val/test (sampled once, no resampling — matches CasMLN) ────
        self._val_dataset_internal = [
            (self._merge_window(k), initial_queries[k]) for k in val_indices
        ]
        self._test_dataset_internal = [
            (self._merge_window(k), initial_queries[k]) for k in test_indices
        ]

        # ── train_seen_nodes (parent behavior) — use initial training queries
        train_fund_ids = set()
        train_stock_ids = set()
        for k in train_indices:
            for snap in self._merge_window(k):
                if etype in snap.edge_types:
                    se = snap[etype].edge_index
                    train_fund_ids.update(se[0].tolist())
                    train_stock_ids.update(se[1].tolist())
            q = initial_queries[k]
            pos_mask = q.edge_label > 0
            if pos_mask.any():
                pos_ei = q.edge_label_index[:, pos_mask]
                train_fund_ids.update(pos_ei[0].tolist())
                train_stock_ids.update(pos_ei[1].tolist())
        self.train_seen_nodes = {'fund': train_fund_ids, 'stock': train_stock_ids}

        # ── Tail-reweighting reference: q33/q67 of original (pre-log/pre-std)
        #    training-positive edge weights. Used by --tail_reweight_alpha to
        #    up-weight the high-weight tertile in the Stage-2 loss.
        all_train_weights = []
        for k in train_indices:
            q = initial_queries[k]
            if hasattr(q, "edge_weight"):
                pos_mask = q.edge_label > 0
                if pos_mask.any():
                    all_train_weights.append(q.edge_weight[pos_mask].cpu().numpy())
        if all_train_weights:
            import numpy as _np
            flat = _np.concatenate(all_train_weights)
            self.weight_q33_train = float(_np.percentile(flat, 33))
            self.weight_q67_train = float(_np.percentile(flat, 67))
        else:
            self.weight_q33_train = 0.0
            self.weight_q67_train = 0.0
        print(f"[CasMLN-literal] training-positive weight tertiles: "
              f"q33={self.weight_q33_train:.6f}, q67={self.weight_q67_train:.6f}")

        # ── Weight standardization (parent behavior; no-op for percent mode).
        # Computed once from the initial training positives. Per-epoch negative
        # resampling doesn't change positive weights, so these stats stay valid
        # across epochs.
        self.weight_mean = None
        self.weight_std = None
        use_nostd = os.environ.get("USE_NOSTD_DATASET", "0").strip().lower() in ("1", "true", "yes")
        if not use_nostd and self.weight_mode in {"market_value_log", "market_value"}:
            all_train_pos = []
            for k in train_indices:
                q = initial_queries[k]
                if hasattr(q, "edge_weight"):
                    mask = q.edge_label > 0
                    if mask.any():
                        all_train_pos.append(q.edge_weight[mask])
            if all_train_pos:
                pos_cat = torch.cat(all_train_pos)
                self.weight_mean = pos_cat.mean()
                self.weight_std = pos_cat.std().clamp(min=1e-6)
            # Apply normalization to fixed val/test datasets (one-time).
            self._val_dataset_internal = [
                (s, self._normalize_query(q)) for (s, q) in self._val_dataset_internal
            ]
            self._test_dataset_internal = [
                (s, self._normalize_query(q)) for (s, q) in self._test_dataset_internal
            ]

    # ────────────────────────────────────────────────────────────────────────
    # train_dataset / val_dataset / test_dataset accessors
    #
    # Setters (added 2026-11-02 for Option β): FundsUnifiedTimeDataset's
    # __init__ assigns `self.{train,val,test}_dataset = [...]` to replace the
    # per-snapshot pairs with unified-graph pairs. The setters stash to
    # `_override_*` attributes; the getters check `_override_*` first and
    # return it when present, otherwise fall through to the per-epoch
    # resampling logic. In snapshot mode no override is set → identical to
    # the pre-override behaviour (zero regression risk).
    # ────────────────────────────────────────────────────────────────────────
    @property
    def train_dataset(self):
        """Per-epoch: resample negatives, apply weight normalization, shuffle.

        Each access (typically once per training epoch by the trainer) returns
        fresh negative samples — matches CasMLN's `EcommUniDataset.train_dataset`
        property which calls `shift_negetive_sample` (= `hetero_linksplit`
        in-place) before returning.

        If `_override_train_dataset` is set (by FundsUnifiedTimeDataset.__init__
        under the CasMLN patch), return the override as-is. Unified graphs
        fold all snapshots once; per-epoch resampling on them would require
        rebuilding the unified graph each epoch, which the unified loader
        does not do by design — so override takes precedence.
        """
        if getattr(self, "_override_train_dataset", None) is not None:
            return self._override_train_dataset
        queries = self._build_queries_for_indices(self._train_indices)
        pairs = [
            (self._merge_window(k), self._normalize_query(queries[k]))
            for k in self._train_indices
        ]
        if self._shuffle_train:
            random.shuffle(pairs)
        return pairs

    @train_dataset.setter
    def train_dataset(self, value):
        self._override_train_dataset = value

    @property
    def val_dataset(self):
        if getattr(self, "_override_val_dataset", None) is not None:
            return self._override_val_dataset
        return self._val_dataset_internal

    @val_dataset.setter
    def val_dataset(self, value):
        self._override_val_dataset = value

    @property
    def test_dataset(self):
        if getattr(self, "_override_test_dataset", None) is not None:
            return self._override_test_dataset
        return self._test_dataset_internal

    @test_dataset.setter
    def test_dataset(self, value):
        self._override_test_dataset = value

    # ────────────────────────────────────────────────────────────────────────
    # Helpers
    # ────────────────────────────────────────────────────────────────────────
    def _merge_window(self, end):
        start = max(0, end - self.time_window)
        return self._time_merge(self._datas[start:end])

    def _normalize_query(self, q):
        """Apply weight standardization (matches parent's _normalize_pairs)."""
        if self.weight_mean is None:
            return q
        qn = q.clone()
        mask = qn.edge_label > 0
        if mask.any():
            qn.edge_weight = qn.edge_weight.clone()
            qn.edge_weight[mask] = (qn.edge_weight[mask] - self.weight_mean) / self.weight_std
            if hasattr(qn, "edge_prev_weight"):
                qn.edge_prev_weight = qn.edge_prev_weight.clone()
                qn.edge_prev_weight[mask] = (
                    qn.edge_prev_weight[mask] - self.weight_mean
                ) / self.weight_std
        return qn

    def _build_queries_for_indices(self, indices):
        """Construct queries for the given snapshot indices using the
        appropriate per-snapshot training universe.

        For training query indices:    prefix accumulator at i (CasMLN's
                                       train_nodes0[i]).
        For val/test/burn-in/gap idxs: final accumulator (CasMLN's
                                       train_nodes0[-1]).
        """
        out = {}
        for i in indices:
            if i in self._train_set_q:
                self._current_funds_universe = self._accum_funds[i]
                self._current_stocks_universe = self._accum_stocks[i]
            else:
                self._current_funds_universe = self._final_train_funds
                self._current_stocks_universe = self._final_train_stocks
            self._current_snapshot_idx = i
            out[i] = self._make_edge_query(
                self._datas[i],
                self._datas[i - 1] if i > 0 else None,
                support_graphs=(
                    self._datas[0:i] if self._lifetime_new
                    else (self._datas[max(0, i - self.time_window):i]
                          if self._strict_new else None)
                ),
            )
        if hasattr(self, '_current_funds_universe'):
            del self._current_funds_universe
        if hasattr(self, '_current_stocks_universe'):
            del self._current_stocks_universe
        if hasattr(self, '_current_snapshot_idx'):
            del self._current_snapshot_idx
        return out

    # ────────────────────────────────────────────────────────────────────────
    # Query construction with per-snapshot training-universe filter (B' style)
    # ────────────────────────────────────────────────────────────────────────
    def _make_edge_query(self, graph, prev_graph=None, support_graphs=None):
        """Filter positives by current universe; sample negatives from the
        unique source/destination nodes in the filtered positives.
        Snapshot graph is NEVER modified.

        Device note: PyG's ``HeteroData.to(device)`` mutates in place. The
        support lists returned by ``_merge_window`` hold direct references
        to ``self._datas[i]``; once a previous ``to_device`` call has run
        (e.g., on the cached val/test pairs in ``_LiveWrapper.__init__``),
        those snapshots have already been moved to GPU. The body of this
        function leans heavily on Python ``set``/``dict`` bookkeeping fed by
        ``.tolist()`` calls, so we pull the small handful of graph fields we
        touch to CPU here. Downstream ``to_device(pairs, device)`` will move
        the resulting query back to the trainer's device.

        Exhaustive mode: when env ``EXHAUSTIVE_TEST=1`` AND this snapshot
        is in val/test (NOT in self._train_set_q), build the query as the
        cartesian product of (current universe funds × current universe
        stocks) — one row per (f, s) pair, ``edge_label`` = 1 iff
        (f, s) is a positive in this snapshot, ``edge_weight`` = the
        per-edge target weight if positive else 0.0, ``edge_continue`` /
        ``edge_prev_weight`` follow the same support-union logic as the
        sampled path. Used for dense PID-evaluation scoring; never fires
        during training.
        """
        etype = ('fund', 'holds_stock', 'stock')
        edge_index = graph[etype].edge_index.cpu()
        if edge_index.size(1) == 0:
            return self._empty_query()

        funds_set = self._current_funds_universe
        stocks_set = self._current_stocks_universe
        if not funds_set or not stocks_set:
            return self._empty_query()

        # Exhaustive cartesian product (val/test only, opt-in via env var).
        # Rationale: PID evaluation needs scores for every (fund, stock) pair
        # in the active universe to fairly compare against academic baselines
        # (Sias ΔIO / Lou FIT) computed over the full holdings universe.
        # Restricted to val/test snapshot indices so burn-in/gap snapshots
        # (which __init__ also iterates) stay cheap.
        _ex_idx = getattr(self, "_current_snapshot_idx", None)
        _val_test_set = getattr(self, "_val_test_set_q", None)
        _exhaustive_active = (
            os.environ.get("EXHAUSTIVE_TEST", "0") == "1"
            and _val_test_set is not None
            and _ex_idx is not None
            and _ex_idx in _val_test_set
        )
        if _exhaustive_active:
            return self._make_edge_query_exhaustive(
                graph, edge_index, prev_graph, support_graphs,
            )

        # Device-agnostic: PyG's HeteroData.to(device) does a shallow copy and
        # mutates the shared stores, so under per-epoch resampling the
        # underlying datas can be on GPU when this method runs again. Build
        # all helper tensors on whatever device edge_index lives on.
        ei_device = edge_index.device

        f_arr = edge_index[0].tolist()
        s_arr = edge_index[1].tolist()
        keep_pos = torch.tensor(
            [(f in funds_set) and (s in stocks_set)
             for f, s in zip(f_arr, s_arr)],
            dtype=torch.bool,
            device=ei_device,
        )
        pos_edge_index = edge_index[:, keep_pos]
        num_pos = pos_edge_index.size(1)
        if num_pos == 0:
            return self._empty_query()

        num_neg = max(1, int(num_pos * self.neg_sampling_ratio))

        # CasMLN-literal: pool from POST-FILTER unique nodes (hetero_linksplit).
        funds_t = pos_edge_index[0].unique()
        stocks_t = pos_edge_index[1].unique()

        fund_u2c = torch.full((graph['fund'].num_nodes,), -1, dtype=torch.long, device=ei_device)
        fund_u2c[funds_t] = torch.arange(funds_t.size(0), device=ei_device)
        stock_u2c = torch.full((graph['stock'].num_nodes,), -1, dtype=torch.long, device=ei_device)
        stock_u2c[stocks_t] = torch.arange(stocks_t.size(0), device=ei_device)

        compact_edge_index = torch.stack([
            fund_u2c[pos_edge_index[0]],
            stock_u2c[pos_edge_index[1]],
        ])
        neg_compact = negative_sampling(
            compact_edge_index,
            num_nodes=(funds_t.size(0), stocks_t.size(0)),
            num_neg_samples=num_neg,
            method='sparse',
        )
        neg_edge_index = torch.stack([
            funds_t[neg_compact[0]],
            stocks_t[neg_compact[1]],
        ])

        edge_label_index = torch.cat([pos_edge_index, neg_edge_index], dim=1)
        edge_label = torch.cat([
            torch.ones(num_pos, dtype=torch.float),
            torch.zeros(num_neg, dtype=torch.float),
        ])

        # Edge weights (positives only, indexed via keep_pos to stay aligned).
        # All inputs to _edge_weight_from_percent must share a device with
        # pos_edge_index (CPU here per the device note above).
        fund_x = graph['fund'].x.cpu() if hasattr(graph['fund'], 'x') else None
        market_val_full = (graph[etype].market_val.cpu()
                           if hasattr(graph[etype], 'market_val') else None)
        market_val = (market_val_full[keep_pos]
                      if market_val_full is not None and market_val_full.dim() > 0
                      else market_val_full)
        if 'edge_attr' in graph[etype]:
            ea_full = graph[etype].edge_attr.cpu().float()
            ea = ea_full[keep_pos] if ea_full.dim() > 0 else ea_full
            pos_w = self._edge_weight_from_percent(ea, pos_edge_index[0], fund_x, market_val)
        else:
            pos_w = torch.ones(num_pos, dtype=torch.float)
        edge_weight = torch.cat([pos_w.view(-1), torch.zeros(num_neg, dtype=torch.float)])

        # Edge-continuation flags (parent behavior, for filtered positives).
        prev_set = set()
        prev_w_map = {}
        if support_graphs is not None:
            for sg in support_graphs:
                if etype in sg.edge_types:
                    se = sg[etype].edge_index
                    prev_set.update(
                        (int(s), int(d)) for s, d in zip(se[0].tolist(), se[1].tolist())
                    )
        elif prev_graph is not None and etype in prev_graph.edge_types:
            pe = prev_graph[etype].edge_index
            prev_set = set(
                (int(s), int(d)) for s, d in zip(pe[0].tolist(), pe[1].tolist())
            )
        if prev_graph is not None and etype in prev_graph.edge_types:
            pe = prev_graph[etype].edge_index.cpu()
            if hasattr(prev_graph[etype], 'edge_attr'):
                prev_fund_x = (prev_graph['fund'].x.cpu()
                               if hasattr(prev_graph['fund'], 'x') else None)
                prev_market_val = (prev_graph[etype].market_val.cpu()
                                   if hasattr(prev_graph[etype], 'market_val') else None)
                prev_weights = prev_graph[etype].edge_attr.cpu().float()
                prev_vals = self._edge_weight_from_percent(
                    prev_weights, pe[0], prev_fund_x, prev_market_val
                )
                for (s, d), w in zip(zip(pe[0].tolist(), pe[1].tolist()), prev_vals.tolist()):
                    prev_w_map[(int(s), int(d))] = float(w)

        cont_flags = []
        cont_prev_w = []
        for s, d in zip(pos_edge_index[0].tolist(), pos_edge_index[1].tolist()):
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

        # Per-edge fund baseline (parent behavior).
        if os.environ.get("RESIDUAL_PRED", "0") == "1" and prev_graph is not None:
            pe = prev_graph[etype].edge_index
            pa = (prev_graph[etype].edge_attr.float()
                  if hasattr(prev_graph[etype], 'edge_attr') else None)
            fund_medians = {}
            if pa is not None:
                from collections import defaultdict
                buckets = defaultdict(list)
                for (s, _d), w in zip(zip(pe[0].tolist(), pe[1].tolist()), pa.view(-1).tolist()):
                    buckets[int(s)].append(float(w))
                for fid, ws in buckets.items():
                    ws_sorted = sorted(ws)
                    n = len(ws_sorted)
                    fund_medians[fid] = ws_sorted[n // 2] if n else 0.0
            baseline = []
            for s, _d in zip(pos_edge_index[0].tolist(), pos_edge_index[1].tolist()):
                baseline.append(fund_medians.get(int(s), 0.0))
            baseline.extend([0.0] * num_neg)
            query.edge_baseline = torch.tensor(baseline, dtype=torch.float)

        return query

    @staticmethod
    def _empty_query():
        empty = Data()
        empty.edge_label_index = torch.empty((2, 0), dtype=torch.long)
        empty.edge_label = torch.empty((0,), dtype=torch.float)
        empty.edge_weight = torch.empty((0,), dtype=torch.float)
        empty.edge_continue = torch.empty((0,), dtype=torch.float)
        empty.edge_prev_weight = torch.empty((0,), dtype=torch.float)
        return empty

    # ────────────────────────────────────────────────────────────────────────
    # Exhaustive cartesian-product query (val/test only, opt-in via env var)
    # ────────────────────────────────────────────────────────────────────────
    def _make_edge_query_exhaustive(
        self, graph, edge_index, prev_graph=None, support_graphs=None,
    ):
        """Build a dense (fund × stock) query over the per-snapshot active
        universe restricted to support coverage.

        Used for PID-evaluation scoring so model-derived per-stock signals
        cover every (fund, stock) pair the encoder can score, instead of
        only positives + sampled negatives. Triggered when
        ``EXHAUSTIVE_TEST=1`` and the snapshot is val/test.
        """
        etype = ('fund', 'holds_stock', 'stock')
        ei_device = edge_index.device

        # Per-Q active universe in UNIFIED-ROW space: every fund/stock
        # REGISTERED in raw graphs[Q] (from id_idx — captured in __init__,
        # already converted from raw id_idx to row via id_to_row). Broader
        # than edge endpoints — funds with zero positive edges in Q still
        # belong to the academic-baseline panel (Sias ΔIO etc. are computed
        # over the full per-Q institutional set), so we score them too.
        # Edges in `datas[i]` are remapped to rows by _select_snapshot, so
        # the encoder consumes row indexing — these row sets line up with
        # those edges, the encoder embeddings, and the NPZ-output convention.
        snap_idx = getattr(self, "_current_snapshot_idx", None)
        per_snap_funds = getattr(self, "_per_snap_funds", None)
        per_snap_stocks = getattr(self, "_per_snap_stocks", None)
        if (snap_idx is not None
                and per_snap_funds is not None
                and per_snap_stocks is not None
                and 0 <= snap_idx < len(per_snap_funds)):
            funds_Q = set(per_snap_funds[snap_idx])
            stocks_Q = set(per_snap_stocks[snap_idx])
        else:
            # Fallback: edge endpoints from the (already row-remapped) snapshot.
            funds_Q = set(edge_index[0].tolist())
            stocks_Q = set(edge_index[1].tolist())
        if not funds_Q or not stocks_Q:
            return self._empty_query()

        # Support coverage: any fund/stock that appears as an edge endpoint
        # in any support snapshot has a valid encoder embedding. Restricting
        # to these prevents the decoder from scoring nodes the GNN never saw.
        support_funds = set()
        support_stocks = set()
        if support_graphs is not None:
            for sg in support_graphs:
                if etype in sg.edge_types:
                    se = sg[etype].edge_index
                    support_funds.update(se[0].tolist())
                    support_stocks.update(se[1].tolist())
        else:
            support_funds = funds_Q
            support_stocks = stocks_Q

        funds_keep = sorted(funds_Q & support_funds)
        stocks_keep = sorted(stocks_Q & support_stocks)
        if not funds_keep or not stocks_keep:
            return self._empty_query()

        # Cartesian product (Nf, Ns) → (2, Nf*Ns)
        fund_t = torch.tensor(funds_keep, dtype=torch.long, device=ei_device)
        stock_t = torch.tensor(stocks_keep, dtype=torch.long, device=ei_device)
        Nf, Ns = fund_t.numel(), stock_t.numel()
        ff = fund_t.repeat_interleave(Ns)
        ss = stock_t.repeat(Nf)
        edge_label_index = torch.stack([ff, ss])

        # ── Positive set + per-positive weights ──────────────────────────
        f_arr = edge_index[0].tolist()
        s_arr = edge_index[1].tolist()
        pos_set = set(zip(f_arr, s_arr))

        # Compute per-positive weight in the configured weight_mode (mirrors
        # the sampled-path call to _edge_weight_from_percent).
        fund_x = graph['fund'].x.cpu() if hasattr(graph['fund'], 'x') else None
        market_val_full = (graph[etype].market_val.cpu()
                           if hasattr(graph[etype], 'market_val') else None)
        if 'edge_attr' in graph[etype]:
            ea_full = graph[etype].edge_attr.cpu().float()
            pos_weights = self._edge_weight_from_percent(
                ea_full, edge_index[0], fund_x, market_val_full
            ).view(-1).tolist()
        else:
            pos_weights = [1.0] * len(f_arr)
        pos_w_map = {(f, s): w for (f, s), w in zip(zip(f_arr, s_arr), pos_weights)}

        # ── prev-snapshot continuation lookup (mirrors sampled-path) ─────
        prev_set = set()
        prev_w_map = {}
        if support_graphs is not None:
            for sg in support_graphs:
                if etype in sg.edge_types:
                    se = sg[etype].edge_index
                    prev_set.update(
                        (int(s), int(d))
                        for s, d in zip(se[0].tolist(), se[1].tolist())
                    )
        elif prev_graph is not None and etype in prev_graph.edge_types:
            pe = prev_graph[etype].edge_index
            prev_set = set(
                (int(s), int(d))
                for s, d in zip(pe[0].tolist(), pe[1].tolist())
            )
        if prev_graph is not None and etype in prev_graph.edge_types:
            pe = prev_graph[etype].edge_index.cpu()
            if hasattr(prev_graph[etype], 'edge_attr'):
                prev_fund_x = (prev_graph['fund'].x.cpu()
                               if hasattr(prev_graph['fund'], 'x') else None)
                prev_market_val = (prev_graph[etype].market_val.cpu()
                                   if hasattr(prev_graph[etype], 'market_val')
                                   else None)
                prev_weights = prev_graph[etype].edge_attr.cpu().float()
                prev_vals = self._edge_weight_from_percent(
                    prev_weights, pe[0], prev_fund_x, prev_market_val
                )
                for (s, d), w in zip(
                    zip(pe[0].tolist(), pe[1].tolist()), prev_vals.tolist()
                ):
                    prev_w_map[(int(s), int(d))] = float(w)

        # ── Vectorised label / weight / continue lookups ─────────────────
        ff_list = ff.tolist()
        ss_list = ss.tolist()
        n_total = len(ff_list)
        edge_label = torch.zeros(n_total, dtype=torch.float)
        edge_weight = torch.zeros(n_total, dtype=torch.float)
        edge_continue = torch.zeros(n_total, dtype=torch.float)
        edge_prev_weight = torch.zeros(n_total, dtype=torch.float)

        for i, (f, s) in enumerate(zip(ff_list, ss_list)):
            key = (f, s)
            if key in pos_set:
                edge_label[i] = 1.0
                edge_weight[i] = pos_w_map[key]
            if key in prev_set:
                edge_continue[i] = 1.0
            if key in prev_w_map:
                edge_prev_weight[i] = prev_w_map[key]

        query = Data()
        query.edge_label_index = edge_label_index
        query.edge_label = edge_label
        query.edge_weight = edge_weight
        query.edge_continue = edge_continue
        query.edge_prev_weight = edge_prev_weight
        return query
