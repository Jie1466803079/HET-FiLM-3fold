#!/usr/bin/env python3
"""Wrapper that enables the edge-trajectory 'concat-projection' ablation.

Scientific question
-------------------
Given the SAME per-edge GRU trajectory h_e (from EdgeTrajectoryEncoder),
compare two fusion mechanisms for injecting h_e into HGTConv's value path:

  (A) Multiplicative FiLM (baseline: hgtplus_etraj_noauxall_notcetf_...)
      γ, β = FiLM(h_e); v_j = v_j * (1 + γ) + β
  (B) Additive concat-projection (this wrapper)
      v_j = W_V' · [x_src ; h_e]  ≡  v_j + W_h · h_e   (block decomposition)

Everything downstream is unchanged (RTE still added, same softmax, same
aggregation). Text is still ingested as fund features via --use_prospectus;
neither variant uses the TCETF text FiLM branch (no --use_tcetf).

Design
------
Reuses EXISTING EdgeTrajectoryFiLM state without any source edit:
  - γ head is bypassed (returns zeros)   → no multiplicative modulation.
  - β head is repurposed as W_h: `nn.Linear(traj_dim, hidden_dim)`,
    already registered per edge type by the existing constructor, zero-init.
Because HGTConv.message computes `v_j = v_j * (1+γ) + β`, setting γ=0 makes
this `v_j = v_j + β = v_j + W_h·h_e` — exactly the additive concat-projection.

Function-space equivalence to a literal `W_V' · [x_src ; h_e]` follows from
the block decomposition [W_V, W_h] = W_V'. Total parameter count is the
same (d_out × (d_src + 32)). Bias is functionally redundant. The only real
delta from a fresh single-matrix W_V' is initialization: this variant keeps
v_lin unchanged and adds W_h zero-init, so the ablation starts baseline-
identical to `hgtplus_etraj_noauxall_notcetf_...` and diverges only through
learning of W_h. Matches TCETF/static-FiLM convention throughout the repo.

- No source file is edited. Patch applied at import time via runpy.
- Gated by env var ETRAJ_CONCAT=1. If absent, wrapper is a no-op.
- Requires --use_edge_trajectory. Do NOT pass --use_tcetf.

Usage
-----
Identical CLI to scripts/run/run_model_casmln_neg.py — pass through any
arguments. Set ETRAJ_CONCAT=1 in the PBS env to activate the ablation.
"""
import os
import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _install_etraj_concat_patch():
    """Patch EdgeTrajectoryFiLM.forward:
      γ = 0                                 (skip multiplicative modulation)
      β = self.beta[key](edge_attr)         (additive projection W_h · h_e)
    HGTConv.message then produces v_j = v_j*(1+0) + β = v_j + W_h·h_e.
    """
    from core.models.edge_trajectory import EdgeTrajectoryFiLM

    def _patched_forward(self, edge_attr, etype, text_per_edge=None):
        key = "__".join(etype) if isinstance(etype, (list, tuple)) else etype
        if key not in self.beta:
            raise KeyError(
                f"EdgeTrajectoryFiLM has no beta head for etype={etype!r}; "
                f"registered keys: {list(self.beta.keys())}"
            )
        E = edge_attr.size(0)
        # γ = 0  → HGTConv.message: v_j = v_j * (1+0) + β = v_j + β
        γ = edge_attr.new_zeros(E, self.heads, self.head_dim)
        # β = W_h · h_e (additive contribution to v_j).
        # W_h ≡ self.beta[key] is a Linear(traj_dim, hidden_dim) already
        # registered by EdgeTrajectoryFiLM.__init__ and zero-initialized.
        β = self.beta[key](edge_attr).view(-1, self.heads, self.head_dim)
        return γ, β

    EdgeTrajectoryFiLM.forward = _patched_forward
    print(
        "[ETRAJ_CONCAT] Patch installed: γ=0; β=self.beta(h_e). "
        "Effective HGTConv step: v_j = W_V·x_src + W_h·h_e + edge_time_v. "
        "Requires --use_edge_trajectory (do NOT pass --use_tcetf).",
        flush=True,
    )


if os.environ.get("ETRAJ_CONCAT", "0") == "1":
    _install_etraj_concat_patch()
else:
    print(
        "[ETRAJ_CONCAT] env var not set (or 0); behavior unchanged "
        "from run_model_casmln_neg.py.",
        flush=True,
    )

target = PROJECT_ROOT / "scripts" / "run" / "run_model_casmln_neg.py"
runpy.run_path(str(target), run_name="__main__")
