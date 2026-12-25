# core/data/funds_unified_time.py
"""Unified time-aware graph loader for paper-faithful HGT baseline.

Emits one HeteroData per sample containing edges from all T support
quarters [t-T, t-1], each tagged with edge_time = t - observed_quarter
(relative recency, values in {1..T}). Node features follow N1 =
latest-in-window per node. HGT with use_RTE=True operates on this single
graph with varying edge_time, making RTE actually discriminative.

Companion to FundsEdgeWeightDataset — pure additive, snapshot loader
untouched.
"""
from __future__ import annotations
import os
from typing import Any, Dict, List, Optional, Tuple
import torch
from torch_geometric.data import HeteroData

# Reuse the snapshot loader's scaling, split-logic and I/O helpers via
# subclass/wrapper rather than duplication.
from core.data.funds_edge_weight import FundsEdgeWeightDataset


class FundsUnifiedTimeDataset(FundsEdgeWeightDataset):
    """Fold T support snapshots into one time-aware graph.

    Public attributes/methods are a strict superset of FundsEdgeWeightDataset
    so the trainer can hold either loader interchangeably. The only semantic
    difference is that __getitem__(i) returns (unified_HeteroData, query_graph)
    instead of ([snap_0, ..., snap_{T-1}], query_graph).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Parent built self.{train,val,test}_dataset = [(list_of_T_snaps, query), ...]
        # Fold each support list into a unified HeteroData.
        self.train_dataset = [
            (self._build_unified(sl), q) for sl, q in self.train_dataset
        ]
        self.val_dataset = [
            (self._build_unified(sl), q) for sl, q in self.val_dataset
        ]
        self.test_dataset = [
            (self._build_unified(sl), q) for sl, q in self.test_dataset
        ]

    def _build_unified(self, support_snapshots):
        """Fold T support snapshots into one HeteroData with per-edge Δ."""
        T = len(support_snapshots)
        if T == 0:
            raise ValueError("_build_unified called with empty support_snapshots")
        out = HeteroData()
        out._is_unified = True

        # Capture the latest absolute snapshot index BEFORE overwriting edge_time
        # with Δ. The parent's _select_snapshot assigns edge_time = snapshot_idx
        # (constant per snapshot in the snapshot loader). Reading edge_time[0]
        # from the newest snapshot gives us the global quarter index of the
        # most recent support quarter — needed by prospectus text lookup, which
        # expects an absolute index, not a Δ. If unavailable, defaults to 0.
        _latest_abs_idx = 0
        for _etype_probe in (('fund', 'holds_stock', 'stock'),
                             ('stock', 'rev_holds_stock', 'fund')):
            _last_snap = support_snapshots[-1]
            if (_etype_probe in _last_snap.edge_types
                    and hasattr(_last_snap[_etype_probe], 'edge_time')
                    and _last_snap[_etype_probe].edge_time.numel() > 0):
                _latest_abs_idx = int(_last_snap[_etype_probe].edge_time[0].item())
                break
        out._query_snapshot_idx = _latest_abs_idx

        # ===== Node features: latest-in-window (N1) =====
        all_ntypes = set()
        for snap in support_snapshots:
            all_ntypes.update(snap.node_types)
        for ntype in all_ntypes:
            # Walk from newest (idx T-1) back to oldest; first snapshot with
            # features for this ntype wins.
            for q_idx in range(T - 1, -1, -1):
                snap = support_snapshots[q_idx]
                if ntype in snap.node_types and hasattr(snap[ntype], 'x'):
                    out[ntype].x = snap[ntype].x.clone()
                    if hasattr(snap[ntype], 'num_nodes'):
                        out[ntype].num_nodes = snap[ntype].num_nodes
                    break

        # ===== Fund-stock edges: all historical observations, Δ-tagged =====
        fwd = ('fund', 'holds_stock', 'stock')
        rev = ('stock', 'rev_holds_stock', 'fund')
        for etype in (fwd, rev):
            ei_list, et_list, ea_list = [], [], []
            for q_idx, snap in enumerate(support_snapshots):
                if etype not in snap.edge_types:
                    continue
                ei = snap[etype].edge_index
                if ei.numel() == 0:
                    continue
                n_e = ei.size(1)
                delta = T - q_idx  # newest (q_idx=T-1) → Δ=1; oldest (q_idx=0) → Δ=T
                ei_list.append(ei)
                et_list.append(torch.full((n_e,), delta, dtype=torch.long))
                if hasattr(snap[etype], 'edge_attr') and snap[etype].edge_attr is not None:
                    ea = snap[etype].edge_attr
                    if ea.dim() == 1:
                        ea = ea.unsqueeze(-1)
                    ea_list.append(ea)
                else:
                    ea_list.append(torch.zeros(n_e, 1))
            if ei_list:
                out[etype].edge_index = torch.cat(ei_list, dim=1)
                out[etype].edge_time = torch.cat(et_list, dim=0)
                out[etype].edge_attr = torch.cat(ea_list, dim=0)
            else:
                out[etype].edge_index = torch.empty((2, 0), dtype=torch.long)
                out[etype].edge_time = torch.empty((0,), dtype=torch.long)
                out[etype].edge_attr = torch.empty((0, 1))

        # ===== Management edges: deduplicate across window =====
        mc_fwd = ('fund', 'by_company', 'mgmt_company')
        mc_rev = ('mgmt_company', 'rev_by_company', 'fund')
        for etype in (mc_fwd, mc_rev):
            seen = {}  # (src, dst) → smallest Δ (most recent)
            for q_idx, snap in enumerate(support_snapshots):
                if etype not in snap.edge_types:
                    continue
                ei = snap[etype].edge_index
                delta = T - q_idx
                for col in range(ei.size(1)):
                    key = (int(ei[0, col].item()), int(ei[1, col].item()))
                    if key not in seen or delta < seen[key]:
                        seen[key] = delta
            if seen:
                keys_list = list(seen.keys())
                deltas = [seen[k] for k in keys_list]
                ei_t = torch.tensor(keys_list, dtype=torch.long).t().contiguous()
                out[etype].edge_index = ei_t
                out[etype].edge_time = torch.tensor(deltas, dtype=torch.long)
            # If no mgmt edges, leave the edge type absent (don't create empty)

        # ===== Other asset edges (if any), pass through unchanged structure =====
        oa_fwd = ('fund', 'holds_other', 'other_asset')
        oa_rev = ('other_asset', 'rev_holds_other', 'fund')
        for etype in (oa_fwd, oa_rev):
            ei_list, et_list = [], []
            for q_idx, snap in enumerate(support_snapshots):
                if etype not in snap.edge_types:
                    continue
                ei = snap[etype].edge_index
                if ei.numel() == 0:
                    continue
                n_e = ei.size(1)
                delta = T - q_idx
                ei_list.append(ei)
                et_list.append(torch.full((n_e,), delta, dtype=torch.long))
            if ei_list:
                out[etype].edge_index = torch.cat(ei_list, dim=1)
                out[etype].edge_time = torch.cat(et_list, dim=0)

        return out
