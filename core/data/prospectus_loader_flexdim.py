"""Flexible-dimension prospectus loader.

Sibling of ``prospectus_loader.ProspectusEmbeddingLoader``. Same interface and
behavior, but auto-detects the embedding dimension from the H5 file rather
than asserting the OpenAI-hardcoded 1024. Used when loading non-OpenAI
embeddings (e.g. Word2Vec 300-d) that share the same H5 schema but a
different last-axis dimension.

Selected via ``--prospectus_fusion_mode concat`` and wired in by run_model.py.
"""
from __future__ import annotations

from typing import Dict

import h5py
import torch

from core.data.prospectus_loader import ProspectusEmbeddingLoader


class ProspectusEmbeddingLoaderFlexDim(ProspectusEmbeddingLoader):
    def __init__(self, h5_path: str, risk_weight: float = 0.375,
                 device: str = "cpu", mask_invalid_strategy: bool = True):
        if not 0.0 <= risk_weight <= 1.0:
            raise ValueError(f"risk_weight must be in [0,1], got {risk_weight}")
        self.h5_path = h5_path
        self.risk_weight = float(risk_weight)
        self.device = device

        with h5py.File(h5_path, "r") as f:
            self.strategy_emb = torch.from_numpy(f["strategy_emb"][:])
            self.risk_emb = torch.from_numpy(f["risk_emb"][:])
            self.delta_t = torch.from_numpy(f["delta_t"][:]).long()
            self.has_text = torch.from_numpy(f["has_text"][:])

            fund_ids_raw = f["fund_ids"][:]
            self.fund_id_to_row: Dict[int, int] = {}
            for i, fid in enumerate(fund_ids_raw):
                fid_str = fid.decode() if isinstance(fid, bytes) else str(fid)
                self.fund_id_to_row[int(fid_str)] = i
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
        detected_dim = int(self.strategy_emb.shape[-1])
        self.EMB_DIM = detected_dim
        self.mask_invalid_strategy = bool(mask_invalid_strategy)
        if self.mask_invalid_strategy:
            self.strategy_valid = (self.strategy_emb.norm(dim=-1) > 0)
        else:
            self.strategy_valid = torch.ones(
                self.n_funds, len(self.quarter_list), dtype=torch.bool)
        print(
            f"[PROSPECTUS][FLEXDIM] Loaded {self.n_funds} funds × "
            f"{len(self.quarter_list)} quarters × {detected_dim}-d "
            f"(risk_weight={self.risk_weight:.3f}, "
            f"mask_invalid_strategy={self.mask_invalid_strategy}) from {h5_path}"
        )
