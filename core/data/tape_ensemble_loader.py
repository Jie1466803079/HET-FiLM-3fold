"""TAPE ensemble loader: concatenates TA + P + E channels into one stream.

Mirrors TAPE's feature-fusion step (He et al. 2023, arxiv:2305.19523,
github.com/XiaoxinHe/TAPE): the GNN consumes the concatenation of three
text-derived features per node, and its own input projection learns the
per-channel weighting via gradient descent.

Stage mapping (this loader handles Stage 3 input):
  Stage 1: gpt-3.5-turbo zero-shot generates predictions + explanations
           (no LM fine-tuning) — scripts/tape/gpt_query.py
  Stage 2: DeBERTa-base LoRA-fine-tuned twice — once on original prospectus
           text (TA) and once on the LLM explanation text (E) —
           scripts/tape/train_lm.py
  Stage 3: GNN consumes concat[TA, P, E] as the text input. P is built
           one-time at preprocessing by averaging per-stock content
           embeddings over the LLM's top-K predicted tickers (P-b variant).

Inputs (paths read from env var TAPE_EMB_PATHS, comma-separated, in TA,P,E order):
  - TA H5: DeBERTa-base embeddings on prospectus strategy text (768-d)
  - P  H5: avg-of-top-K-predicted-stock-content-emb per fund-quarter (768-d)
  - E  H5: DeBERTa-base embeddings on LLM explanation text (768-d)

Default config: 3 channels × 768-d (DeBERTa-base) = 2304-d concatenated input.

This class is a drop-in for ProspectusEmbeddingLoader so long as
scripts/run/run_model_tape.py rebinds the binding in core.data.prospectus_loader
BEFORE run_model.py reads ProspectusEmbeddingLoader.EMB_DIM at model
construction time (run_model.py:688).
"""
from __future__ import annotations

import os
from typing import List

import h5py
import torch

from core.data.prospectus_loader import ProspectusEmbeddingLoader


class TAPEEnsembleLoader(ProspectusEmbeddingLoader):
    """Concatenates multiple H5 channels along the feature axis.

    Class-attr EMB_DIM defaults to 2304 (= 3 × 768) for TAPE-paper-faithful
    DeBERTa-base + TA/P/E. Override via env var TAPE_EMB_PATHS_DIM if a
    non-default number of channels or per-channel dim is used.
    """

    EMB_DIM = 2304  # default = 3 channels × 768 (DeBERTa-base)

    def __init__(
        self,
        h5_path: str,  # ignored — kept for parent signature compatibility
        risk_weight: float = 0.0,
        device: str = "cpu",
        mask_invalid_strategy: bool = True,
    ):
        paths_str = os.environ.get("TAPE_EMB_PATHS", "")
        paths: List[str] = [p.strip() for p in paths_str.split(",") if p.strip()]
        if len(paths) < 2:
            raise ValueError(
                f"TAPE_EMB_PATHS must list >=2 comma-separated H5 paths "
                f"(TA,P,E recommended); got TAPE_EMB_PATHS={paths_str!r}. "
                f"Refusing to silently fall back to a single-channel run."
            )

        # The parent's __init__ checks shape[-1] == cls.EMB_DIM. Channel-0 is
        # 768-d but cls.EMB_DIM is 2304. Relax the check for the parent init.
        saved_emb_dim = type(self).EMB_DIM
        with h5py.File(paths[0], "r") as f:
            per_channel_d = int(f["strategy_emb"].shape[-1])
        type(self).EMB_DIM = per_channel_d
        try:
            super().__init__(
                paths[0],
                risk_weight=risk_weight,
                device=device,
                mask_invalid_strategy=mask_invalid_strategy,
            )
        finally:
            type(self).EMB_DIM = saved_emb_dim

        ref_shape = self.strategy_emb.shape  # (N, T, per_channel_d)
        extra_strat = [self.strategy_emb]
        extra_risk = [self.risk_emb]
        for p in paths[1:]:
            with h5py.File(p, "r") as f:
                cs = torch.from_numpy(f["strategy_emb"][:])
                cr = torch.from_numpy(f["risk_emb"][:])
            if cs.shape != ref_shape:
                raise ValueError(
                    f"TAPE channel H5 {p} strategy_emb shape {tuple(cs.shape)} "
                    f"!= channel-0 TA shape {tuple(ref_shape)}"
                )
            if cr.shape != ref_shape:
                raise ValueError(
                    f"TAPE channel H5 {p} risk_emb shape {tuple(cr.shape)} "
                    f"!= channel-0 TA shape {tuple(ref_shape)}"
                )
            extra_strat.append(cs)
            extra_risk.append(cr)

        # Concatenate along feature dim. New last-dim = n_channels * per_channel_d.
        self.strategy_emb = torch.cat(extra_strat, dim=-1)
        self.risk_emb = torch.cat(extra_risk, dim=-1)
        self.n_channels = len(paths)
        self.EMB_DIM = per_channel_d * self.n_channels  # instance attr

        if self.EMB_DIM != type(self).EMB_DIM:
            raise ValueError(
                f"TAPEEnsembleLoader class EMB_DIM={type(self).EMB_DIM} "
                f"!= concatenated EMB_DIM={self.EMB_DIM}. "
                f"The wrapper must set TAPEEnsembleLoader.EMB_DIM = "
                f"n_channels * per_channel_d before model construction."
            )

        # Recompute strategy_valid using the concatenated tensor: a cell is
        # valid if ANY channel has non-zero contribution. Upstream cold-start
        # cells zero all channels by construction, so OR preserves cold-start.
        if self.mask_invalid_strategy:
            chunks = self.strategy_emb.split(per_channel_d, dim=-1)
            any_nonzero = torch.zeros(chunks[0].shape[:-1], dtype=torch.bool)
            for ch in chunks:
                any_nonzero = any_nonzero | (ch.norm(dim=-1) > 0)
            self.strategy_valid = any_nonzero

        print(
            f"[TAPE] Concatenated {self.n_channels} channels × {per_channel_d}-d "
            f"→ EMB_DIM={self.EMB_DIM} "
            f"({self.n_funds} funds × {len(self.quarter_list)} quarters) "
            f"from:\n  " + "\n  ".join(paths)
        )

    # All consumer-facing methods (get_fund_text_features, get_fund_strategy_risk,
    # get_strategy_endpoints, get_strategy_delta, get_fund_strategy_only) are
    # inherited unchanged. Each indexes strategy_emb/risk_emb at (rows, qi) and
    # returns the last-dim slice — width is now n_channels * per_channel_d.
    # The downstream model is only told the new text_dim via the class-attr
    # EMB_DIM; the rest of the data path is dim-agnostic.
