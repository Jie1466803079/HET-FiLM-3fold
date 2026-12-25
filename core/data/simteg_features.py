"""Inject SimTeG embeddings into fund node features (replace or concat).

Only modifies fund features; mgmt_company and stock features are unchanged.
Preserves the canonical 3-node-type heterogeneous graph used by all CSV jobs.
"""
import h5py
import numpy as np
import torch


class SimTeGFundFeatures:
    EMB_DIM = 1024

    def __init__(self, h5_path, mode="concat"):
        assert mode in ("replace", "concat")
        self.mode = mode
        self.h5_path = h5_path
        with h5py.File(h5_path, "r") as f:
            self.emb = torch.from_numpy(f["strategy_emb"][:])  # (N, T, 1024)
            fund_ids_raw = f["fund_ids"][:]
            self.fund_id_to_row = {}
            for i, fid in enumerate(fund_ids_raw):
                s = fid.decode() if isinstance(fid, (bytes, np.bytes_)) else str(fid)
                self.fund_id_to_row[int(s)] = i
        if self.fund_id_to_row:
            mx = max(self.fund_id_to_row.keys())
            self._lut = torch.full((mx + 1,), -1, dtype=torch.long)
            for fid, r in self.fund_id_to_row.items():
                self._lut[fid] = r
        else:
            self._lut = torch.empty(0, dtype=torch.long)
        print(f"[SimTeGFeatures] loaded {self.emb.shape[0]} funds × "
              f"{self.emb.shape[1]} quarters, mode={mode}, h5={h5_path}")

    def gather(self, fund_id_idx, quarter_idx):
        """Return (B, 1024) embedding for given global fund_id_idx values at quarter q."""
        if self._lut.numel() == 0:
            return torch.zeros(fund_id_idx.shape[0], self.EMB_DIM, dtype=self.emb.dtype)
        clamped = fund_id_idx.clamp(min=0, max=self._lut.numel() - 1)
        rows = torch.where(
            (fund_id_idx >= 0) & (fund_id_idx < self._lut.numel()),
            self._lut[clamped],
            torch.full_like(fund_id_idx, -1),
        )
        out = torch.zeros(fund_id_idx.shape[0], self.EMB_DIM, dtype=self.emb.dtype)
        valid = rows >= 0
        if valid.any():
            out[valid] = self.emb[rows[valid], quarter_idx]
        return out

    def apply(self, fund_x, fund_id_idx, quarter_idx):
        """Apply replace/concat to a fund feature tensor at a given quarter."""
        z = self.gather(fund_id_idx, quarter_idx).to(fund_x.device, fund_x.dtype)
        if self.mode == "replace":
            return z
        return torch.cat([fund_x, z], dim=-1)
