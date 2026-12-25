"""Prospectus embedding loader for fund nodes (OpenAI text-embedding-3-large).

Simplified version per 2026-04-07 spec:
- Loads strategy_emb + risk_emb at 1024-d from the OpenAI embeddings H5
- Computes abs_emb on the fly with configurable risk_weight
- Returns only the features the simplified ProspectusTextFusion needs
  (abs_emb + delta_t). Cold-start (unmapped fund) → abs_emb=0, delta_t=-1.
"""
from __future__ import annotations

from typing import Dict

import h5py
import torch


class ProspectusEmbeddingLoader:  # PROSPECTUS_INTEGRATION
    EMB_DIM = 1024
    N_QUARTERS = 65

    def __init__(self, h5_path: str, risk_weight: float = 0.375, device: str = "cpu",
                 mask_invalid_strategy: bool = True):
        if not 0.0 <= risk_weight <= 1.0:
            raise ValueError(f"risk_weight must be in [0,1], got {risk_weight}")
        self.h5_path = h5_path
        self.risk_weight = float(risk_weight)
        self.device = device

        with h5py.File(h5_path, "r") as f:
            self.strategy_emb = torch.from_numpy(f["strategy_emb"][:])  # (N,65,1024)
            self.risk_emb = torch.from_numpy(f["risk_emb"][:])          # (N,65,1024)
            self.delta_t = torch.from_numpy(f["delta_t"][:]).long()      # (N,65)
            self.has_text = torch.from_numpy(f["has_text"][:])          # (N,65) bool

            fund_ids_raw = f["fund_ids"][:]
            self.fund_id_to_row: Dict[int, int] = {}
            for i, fid in enumerate(fund_ids_raw):
                fid_str = fid.decode() if isinstance(fid, bytes) else str(fid)
                self.fund_id_to_row[int(fid_str)] = i
            # Vectorized LUT so get_fund_text_features avoids a per-call Python loop.
            # max_fund_id is bounded by the unified node ID range (~25K for this dataset),
            # so the LUT is tiny. -1 sentinel marks unmapped (cold-start) fund IDs.
            if len(self.fund_id_to_row) > 0:
                max_fid = max(self.fund_id_to_row.keys())
                self._fund_id_lut = torch.full((max_fid + 1,), -1, dtype=torch.long)
                for fid, r in self.fund_id_to_row.items():
                    self._fund_id_lut[fid] = r
            else:
                self._fund_id_lut = torch.empty(0, dtype=torch.long)

            quarters_raw = f["snapshot_quarters"][:]
            self.quarter_list = [
                q.decode() if isinstance(q, bytes) else str(q) for q in quarters_raw
            ]
            self.quarter_to_idx = {q: i for i, q in enumerate(self.quarter_list)}

        self.n_funds = self.strategy_emb.shape[0]
        if self.strategy_emb.shape[-1] != self.EMB_DIM:
            raise ValueError(
                f"Expected {self.EMB_DIM}-d embeddings, got {self.strategy_emb.shape[-1]}"
            )
        # Case-3 mask: strategy embedding is all-zero where the source filing's
        # strategy section was empty (extraction failure). These cells were
        # silently feeding zero vectors into fusion with delta_t!=-1 — promote
        # them into the cold-start path. ~4,658 cells affected in the current H5
        # (see docs/plans/2026-05-17-case3-strategy-masking.md).
        self.mask_invalid_strategy = bool(mask_invalid_strategy)
        if self.mask_invalid_strategy:
            self.strategy_valid = (self.strategy_emb.norm(dim=-1) > 0)
        else:
            # All-True mask reproduces pre-fix behavior; only fund-mapping
            # cold-start is filtered.
            self.strategy_valid = torch.ones(
                self.n_funds, len(self.quarter_list), dtype=torch.bool)
        print(
            f"[PROSPECTUS] Loaded {self.n_funds} funds × {len(self.quarter_list)} "
            f"quarters (risk_weight={self.risk_weight:.3f}, "
            f"mask_invalid_strategy={self.mask_invalid_strategy}) from {h5_path}"
        )

    def timestamp_to_quarter_idx(self, timestamp) -> int:
        """Map a pandas Timestamp (or 'YYYYQN' string) to HDF5 quarter index."""
        if hasattr(timestamp, "year"):
            q = (timestamp.month - 1) // 3 + 1
            quarter_str = f"{timestamp.year}Q{q}"
        else:
            quarter_str = str(timestamp)
        return self.quarter_to_idx.get(quarter_str, -1)

    def _lookup_rows(self, fund_ids: torch.Tensor):
        """Vectorized fund_id → (rows, valid) lookup. Replaces per-fund Python loops."""
        fids = fund_ids.long().cpu()
        lut = self._fund_id_lut
        in_range = (fids >= 0) & (fids < lut.numel())
        clipped = torch.where(in_range, fids, torch.zeros_like(fids))
        raw_rows = lut[clipped]
        valid = in_range & (raw_rows >= 0)
        rows = torch.where(valid, raw_rows, torch.zeros_like(raw_rows))
        return rows, valid

    def get_fund_text_features(
        self,
        fund_ids: torch.Tensor,
        quarter_idx: int,
    ) -> Dict[str, torch.Tensor]:
        """Return {abs_emb (N,1024), delta_t (N,)} for the given funds at quarter_idx.

        Unmapped fund ids → abs_emb=0 and delta_t=-1 (cold-start, hard zero in fusion).
        """
        qi = int(quarter_idx)
        rows, mapped = self._lookup_rows(fund_ids)
        # Fold Case-3 (zero-norm strategy) into the validity mask so downstream
        # fusion treats these cells as cold-start.
        valid = mapped & self.strategy_valid[rows, qi]

        strat = self.strategy_emb[rows, qi]
        if self.risk_weight == 0.0:
            abs_e = strat.clone()
        elif self.risk_weight == 1.0:
            abs_e = self.risk_emb[rows, qi].clone()
        else:
            risk = self.risk_emb[rows, qi]
            abs_e = self.risk_weight * risk + (1.0 - self.risk_weight) * strat
            abs_e = abs_e.clone()
        abs_e[~valid] = 0.0

        dt = self.delta_t[rows, qi].clone()
        dt[~valid] = -1
        return {"abs_emb": abs_e, "delta_t": dt}

    def get_fund_strategy_risk(
        self,
        fund_ids: torch.Tensor,
        quarter_idx: int,
    ) -> Dict[str, torch.Tensor]:
        """Return per-section strategy and risk embeddings for the given funds.

        Sibling of get_fund_text_features() that returns the raw 1024-d strategy
        and risk embeddings separately, without collapsing them into the
        risk-weighted abs_emb. Used by the node-level prospectus modulation in
        CMLN (--use_prospectus_node).

        Args:
            fund_ids: (N,) tensor of unified fund node IDs
            quarter_idx: HDF5 quarter index in [0, N_QUARTERS)

        Returns:
            dict with keys:
                strategy_emb: (N, 1024) — zero for unmapped funds
                risk_emb:     (N, 1024) — zero for unmapped funds
                delta_t:      (N,) long — -1 for unmapped funds
        """
        qi = int(quarter_idx)
        rows, mapped = self._lookup_rows(fund_ids)
        valid = mapped & self.strategy_valid[rows, qi]

        strat = self.strategy_emb[rows, qi].clone()
        risk  = self.risk_emb[rows, qi].clone()
        strat[~valid] = 0.0
        risk[~valid]  = 0.0

        dt = self.delta_t[rows, qi].clone()
        dt[~valid] = -1
        return {"strategy_emb": strat, "risk_emb": risk, "delta_t": dt}

    def get_strategy_endpoints(
        self,
        fund_ids: torch.Tensor,
        quarter_idx: int,
    ) -> Dict[str, torch.Tensor]:
        """Strategy-only embeddings at quarters qi and qi-1, as separate tensors.

        Used by --use_jacobian_ratio_gate to compute MLP local sensitivity:
            log_ratio = log(|abs_proj(strategy_t) - abs_proj(strategy_{t-1})|) -
                        log(|strategy_t - strategy_{t-1}|)

        Returns:
            strategy_t:   (N, 1024) — strategy embedding at quarter qi
            strategy_tm1: (N, 1024) — strategy embedding at quarter qi-1 (or qi if qi==0)
            valid:        (N,) bool — False if qi==0, or either side cold-start
        """
        N = fund_ids.shape[0]
        qi = int(quarter_idx)
        rows, mapped = self._lookup_rows(fund_ids)

        if qi <= 0:
            return {
                "strategy_t":   torch.zeros(N, self.EMB_DIM),
                "strategy_tm1": torch.zeros(N, self.EMB_DIM),
                "valid":        torch.zeros(N, dtype=torch.bool),
            }

        strat_t   = self.strategy_emb[rows, qi].clone()
        strat_tm1 = self.strategy_emb[rows, qi - 1].clone()

        dt_t   = self.delta_t[rows, qi]
        dt_tm1 = self.delta_t[rows, qi - 1]
        valid = (
            mapped
            & (dt_t != -1) & (dt_tm1 != -1)
            & self.strategy_valid[rows, qi]
            & self.strategy_valid[rows, qi - 1]
        )
        # For invalid funds, zero both endpoints so log_ratio ends up at 0 (neutral)
        strat_t[~valid]   = 0.0
        strat_tm1[~valid] = 0.0

        return {"strategy_t": strat_t, "strategy_tm1": strat_tm1, "valid": valid}

    def get_strategy_delta(
        self,
        fund_ids: torch.Tensor,
        quarter_idx: int,
    ) -> Dict[str, torch.Tensor]:
        """Strategy-only embedding delta: ΔE = strategy_t − strategy_{t−1}.

        Used by TextBehaviorAlignment (Option 1). Risk-section text is excluded
        by construction — this method ignores risk_emb regardless of risk_weight.

        Returns:
            delta_E: (N, 1024) — zero for cold-start or quarter 0.
            valid:   (N,) bool — False if quarter_idx == 0, or either side is unmapped
                                 / cold-start (delta_t == −1).
        """
        N = fund_ids.shape[0]
        qi = int(quarter_idx)
        rows, mapped = self._lookup_rows(fund_ids)

        if qi <= 0:
            delta_E = torch.zeros(N, self.EMB_DIM)
            valid = torch.zeros(N, dtype=torch.bool)
            return {"delta_E": delta_E, "valid": valid}

        strat_t = self.strategy_emb[rows, qi].clone()
        strat_tm1 = self.strategy_emb[rows, qi - 1].clone()
        delta_E = strat_t - strat_tm1

        # Require both endpoints to have real (non-cold-start) text.
        dt_t = self.delta_t[rows, qi]
        dt_tm1 = self.delta_t[rows, qi - 1]
        valid = (
            mapped
            & (dt_t != -1) & (dt_tm1 != -1)
            & self.strategy_valid[rows, qi]
            & self.strategy_valid[rows, qi - 1]
        )
        delta_E[~valid] = 0.0

        return {"delta_E": delta_E, "valid": valid}

    def get_fund_strategy_only(
        self,
        fund_ids: torch.Tensor,
        quarter_idx: int,
    ) -> Dict[str, torch.Tensor]:
        """Strategy-only feature extraction (no risk, no abs_emb, no risk_weight).

        Convenience getter for callers that consume strategy as the sole text
        signal (the riskweight=0 setting). Mirrors get_fund_text_features but
        skips the risk-mixing math.

        Returns:
            strategy_emb: (N, 1024) — zero for cold-start AND Case-3 cells
            delta_t:      (N,) long — -1 for cold-start AND Case-3 cells
        """
        qi = int(quarter_idx)
        rows, mapped = self._lookup_rows(fund_ids)
        valid = mapped & self.strategy_valid[rows, qi]

        strat = self.strategy_emb[rows, qi].clone()
        strat[~valid] = 0.0

        dt = self.delta_t[rows, qi].clone()
        dt[~valid] = -1
        return {"strategy_emb": strat, "delta_t": dt}
