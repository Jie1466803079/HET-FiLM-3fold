# HET-FiLM

**HET-FiLM is a heterogeneous graph transformer in which each message is
modulated by the GRU-encoded weight history of the specific edge that
carries it — the first conditioning of message passing on the trajectory
of a continuous edge attribute, demonstrated on a sparse, intermittent-edge
regime (mutual-fund holdings) where every existing dynamic-heterogeneous
and text-attributed-graph baseline falls short on both ranking and weight
regression.**

Companion code for the paper submission. Evaluated under a **3-fold
temporal cross-validation** on the US CRSP + SEC EDGAR panel
(2005Q3–2021Q3, 65 quarters) against 12 baselines spanning static-
homogeneous, static-heterogeneous, dynamic-heterogeneous and
text-attributed-graph categories.

## Quick start

```bash
# 0. Clone and enter the repository
git clone https://github.com/Jie1466803079/HET-FiLM-3fold.git
cd HET-FiLM-3fold

# 1. Environment (CUDA 11.8 host, Python 3.9+)
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
pip install torch-scatter torch-sparse torch-cluster \
    -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
pip install -r requirements.txt
pip install -e .

# 2. Data — fetch from OneDrive (URLs in scripts/data_manifest.txt; see DATA.md)
export DATA_ROOT=/scratch/hetfilm-data
bash scripts/download_data.sh

# 3. Reproduce HET-FiLM across the three temporal folds (10 seeds each)
export REPO_ROOT=$PWD
for FOLD in 1 2 3; do
  qsub -v FOLD=$FOLD configs/us/us_hetfilm_3fold.pbs
done

# 4. Aggregate results into a per-fold CSV
python scripts/analysis/parse_3fold.py --root logs --out_dir logs
```

Every model in the baselines table has a matching
`configs/us/us_<model>_3fold.pbs`; the HET-FiLM ablation variants live
under `configs/us/us_hetfilm_abl_*_3fold.pbs`.
See `HOW_TO_REPRODUCE.md` for the row-to-script mapping.

## 3-fold temporal cross-validation

The three folds cover non-overlapping test periods spanning 2015–2021 and
cover three distinct market regimes:

| Fold | Train quarters | Val quarters | Test window | Regime |
|---|---|---|---|---|
| Fold 1 | 8–32 | 35–38 | 41–48 | 2016 volatility followed by 2017 calm |
| Fold 2 | 8–40 | 43–46 | 49–56 | late-2018 selloff |
| Fold 3 | 8–48 | 51–54 | 57–64 | COVID shock and recovery |

Submit any model with `qsub -v FOLD={1,2,3} configs/us/<model>_3fold.pbs`.
All 3-fold PBS files share the same uniform protocol — 10 seeds (42–51),
identical two-stage curriculum, same support window, same negative
sampling (CasMLN-literal 1:1 training-universe negatives), same
hyperparameters, same frozen 1024-d prospectus text channel concatenated
with numerical fund features. HGT+ and TAPE additionally use the
paper-faithful relative temporal encoding (RTE) via `--unified_time_graph`.

### Headline 3-fold results

Entry subset (genuinely new positions), reported as the mean ± standard
deviation across the three per-fold means (standard k-fold uncertainty;
10 seeds per fold). HET-FiLM wins 14 of 15 metric × fold cells; the single
exception is F3 AUC, where SE-HTGNN's result is statistically indistinguishable
from HET-FiLM's (Δ=0.0018, p=0.61, paired *t*-test). On the regression trio
(MAE, RMSE, R²) HET-FiLM wins every cell, every fold, at p ≤ 10⁻³.

| Model | AUC ↑ | AP ↑ | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---|---|---|---|---|
| GCN      | 0.8187 ± 0.0169 | 0.7955 ± 0.0146 | 0.4842 ± 0.0228 | 0.7480 ± 0.0483 | 0.2273 ± 0.0495 |
| GAT      | 0.8579 ± 0.0063 | 0.8281 ± 0.0039 | 0.4846 ± 0.0508 | 0.7474 ± 0.0626 | 0.2272 ± 0.0805 |
| R-GCN    | 0.8634 ± 0.0132 | 0.8343 ± 0.0143 | 0.4593 ± 0.0482 | 0.7222 ± 0.0599 | 0.2797 ± 0.0823 |
| HAN      | 0.8292 ± 0.0088 | 0.7940 ± 0.0109 | 0.4911 ± 0.0304 | 0.7657 ± 0.0555 | 0.1901 ± 0.0667 |
| DySAT    | 0.7541 ± 0.0271 | 0.7314 ± 0.0278 | 0.5343 ± 0.0688 | 0.8312 ± 0.0990 | 0.0192 ± 0.1657 |
| HTGNN    | 0.8336 ± 0.0064 | 0.8035 ± 0.0068 | 0.4703 ± 0.0334 | 0.7477 ± 0.0448 | 0.2258 ± 0.0551 |
| SE-HTGNN | 0.8660 ± 0.0095 | 0.8371 ± 0.0065 | 0.4252 ± 0.0267 | 0.6885 ± 0.0442 | 0.3456 ± 0.0502 |
| DHGAS    | 0.8698 ± 0.0100 | 0.8440 ± 0.0090 | 0.4626 ± 0.0419 | 0.7342 ± 0.0535 | 0.2568 ± 0.0648 |
| CasMLN   | 0.8654 ± 0.0120 | 0.8393 ± 0.0110 | 0.4719 ± 0.0497 | 0.7358 ± 0.0592 | 0.2500 ± 0.0866 |
| HGT+     | 0.8700 ± 0.0126 | 0.8431 ± 0.0125 | 0.4637 ± 0.0462 | 0.7264 ± 0.0602 | 0.2712 ± 0.0815 |
| TAPE     | 0.8551 ± 0.0202 | 0.8277 ± 0.0208 | 0.4872 ± 0.0388 | 0.7600 ± 0.0490 | 0.2034 ± 0.0512 |
| **HET-FiLM** | **0.8797 ± 0.0138** | **0.8545 ± 0.0140** | **0.4094 ± 0.0256** | **0.6632 ± 0.0362** | **0.3920 ± 0.0352** |

### Per-fold breakdown

Each cell is the mean ± standard deviation over 10 seeds (42–51) within that fold. HET-FiLM row in bold wins every metric in every fold except F3 AUC, where it ties with SE-HTGNN (Δ=0.0018, p=0.61, paired *t*-test).

#### Fold 1 — 2016 volatility / 2017 calm

| Model | AUC ↑ | AP ↑ | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---|---|---|---|---|
| GCN | 0.7995 ± 0.0041 | 0.7829 ± 0.0056 | 0.5099 ± 0.0021 | 0.7901 ± 0.0070 | 0.1734 ± 0.0142 |
| GAT | 0.8506 ± 0.0067 | 0.8245 ± 0.0061 | 0.5355 ± 0.0131 | 0.8023 ± 0.0108 | 0.1439 ± 0.0246 |
| R-GCN | 0.8525 ± 0.0028 | 0.8228 ± 0.0036 | 0.5064 ± 0.0094 | 0.7831 ± 0.0079 | 0.1856 ± 0.0184 |
| HAN | 0.8205 ± 0.0063 | 0.7901 ± 0.0062 | 0.5243 ± 0.0036 | 0.8186 ± 0.0058 | 0.1142 ± 0.0122 |
| DySAT | 0.7387 ± 0.1733 | 0.7167 ± 0.1631 | 0.5826 ± 0.1191 | 0.8906 ± 0.1639 | −0.0868 ± 0.4227 |
| HTGNN | 0.8262 ± 0.0049 | 0.7958 ± 0.0075 | 0.5065 ± 0.0058 | 0.7943 ± 0.0096 | 0.1637 ± 0.0206 |
| SE-HTGNN | 0.8558 ± 0.0060 | 0.8296 ± 0.0067 | 0.4529 ± 0.0033 | 0.7337 ± 0.0052 | 0.2877 ± 0.0100 |
| DHGAS | 0.8603 ± 0.0031 | 0.8356 ± 0.0027 | 0.5044 ± 0.0064 | 0.7841 ± 0.0046 | 0.1848 ± 0.0096 |
| CasMLN | 0.8522 ± 0.0040 | 0.8271 ± 0.0055 | 0.5256 ± 0.0149 | 0.7990 ± 0.0157 | 0.1499 ± 0.0364 |
| HGT+ | 0.8606 ± 0.0038 | 0.8345 ± 0.0044 | 0.5121 ± 0.0062 | 0.7853 ± 0.0065 | 0.1798 ± 0.0136 |
| TAPE | 0.8537 ± 0.0041 | 0.8280 ± 0.0029 | 0.5276 ± 0.0124 | 0.8027 ± 0.0093 | 0.1474 ± 0.0212 |
| **HET-FiLM** | **0.8709 ± 0.0023** | **0.8471 ± 0.0032** | **0.4361 ± 0.0036** | **0.6985 ± 0.0036** | **0.3515 ± 0.0067** |

#### Fold 2 — late-2018 selloff

| Model | AUC ↑ | AP ↑ | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---|---|---|---|---|
| GCN | 0.8317 ± 0.0054 | 0.8115 ± 0.0059 | 0.4764 ± 0.0089 | 0.7586 ± 0.0127 | 0.2380 ± 0.0249 |
| GAT | 0.8613 ± 0.0045 | 0.8322 ± 0.0054 | 0.4845 ± 0.0152 | 0.7609 ± 0.0249 | 0.2332 ± 0.0503 |
| R-GCN | 0.8781 ± 0.0030 | 0.8503 ± 0.0043 | 0.4615 ± 0.0071 | 0.7200 ± 0.0134 | 0.3151 ± 0.0254 |
| HAN | 0.8381 ± 0.0039 | 0.8063 ± 0.0042 | 0.4843 ± 0.0056 | 0.7705 ± 0.0080 | 0.2161 ± 0.0161 |
| DySAT | 0.7383 ± 0.1306 | 0.7140 ± 0.1249 | 0.5647 ± 0.1183 | 0.8860 ± 0.1579 | −0.0659 ± 0.3921 |
| HTGNN | 0.8383 ± 0.0052 | 0.8061 ± 0.0046 | 0.4635 ± 0.0053 | 0.7439 ± 0.0080 | 0.2690 ± 0.0158 |
| SE-HTGNN | 0.8679 ± 0.0035 | 0.8410 ± 0.0042 | 0.4230 ± 0.0042 | 0.6864 ± 0.0078 | 0.3771 ± 0.0141 |
| DHGAS | 0.8802 ± 0.0026 | 0.8536 ± 0.0037 | 0.4630 ± 0.0046 | 0.7407 ± 0.0098 | 0.2754 ± 0.0191 |
| CasMLN | 0.8755 ± 0.0033 | 0.8485 ± 0.0032 | 0.4626 ± 0.0154 | 0.7271 ± 0.0243 | 0.3009 ± 0.0473 |
| HGT+ | 0.8844 ± 0.0026 | 0.8574 ± 0.0030 | 0.4587 ± 0.0075 | 0.7292 ± 0.0144 | 0.2974 ± 0.0277 |
| TAPE | 0.8759 ± 0.0024 | 0.8483 ± 0.0031 | 0.4836 ± 0.0068 | 0.7709 ± 0.0183 | 0.2150 ± 0.0373 |
| **HET-FiLM** | **0.8956 ± 0.0027** | **0.8707 ± 0.0047** | **0.4071 ± 0.0024** | **0.6651 ± 0.0065** | **0.4156 ± 0.0113** |

#### Fold 3 — COVID shock and recovery

| Model | AUC ↑ | AP ↑ | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---|---|---|---|---|
| GCN | 0.8248 ± 0.0071 | 0.7920 ± 0.0082 | 0.4663 ± 0.0107 | 0.6953 ± 0.0074 | 0.2706 ± 0.0186 |
| GAT | 0.8619 ± 0.0065 | 0.8274 ± 0.0062 | 0.4339 ± 0.0098 | 0.6792 ± 0.0128 | 0.3045 ± 0.0267 |
| R-GCN | 0.8596 ± 0.0049 | 0.8297 ± 0.0035 | 0.4100 ± 0.0052 | 0.6634 ± 0.0050 | 0.3385 ± 0.0103 |
| HAN | 0.8290 ± 0.0052 | 0.7857 ± 0.0061 | 0.4646 ± 0.0167 | 0.7080 ± 0.0076 | 0.2398 ± 0.0188 |
| DySAT | 0.7854 ± 0.1746 | 0.7635 ± 0.1592 | 0.4556 ± 0.0790 | 0.7169 ± 0.1008 | 0.2101 ± 0.2434 |
| HTGNN | 0.8362 ± 0.0038 | 0.8085 ± 0.0037 | 0.4408 ± 0.0134 | 0.7048 ± 0.0181 | 0.2447 ± 0.0497 |
| SE-HTGNN | 0.8744 ± 0.0046 | 0.8407 ± 0.0065 | 0.3998 ± 0.0059 | 0.6453 ± 0.0074 | 0.3720 ± 0.0156 |
| DHGAS | 0.8688 ± 0.0060 | 0.8428 ± 0.0055 | 0.4205 ± 0.0052 | 0.6777 ± 0.0049 | 0.3103 ± 0.0103 |
| CasMLN | 0.8685 ± 0.0056 | 0.8422 ± 0.0052 | 0.4276 ± 0.0117 | 0.6815 ± 0.0147 | 0.2991 ± 0.0346 |
| HGT+ | 0.8652 ± 0.0106 | 0.8372 ± 0.0103 | 0.4202 ± 0.0050 | 0.6649 ± 0.0033 | 0.3363 ± 0.0069 |
| TAPE | 0.8356 ± 0.0131 | 0.8068 ± 0.0111 | 0.4503 ± 0.0111 | 0.7066 ± 0.0147 | 0.2478 ± 0.0326 |
| **HET-FiLM** | **0.8726 ± 0.0082** | **0.8459 ± 0.0073** | **0.3851 ± 0.0052** | **0.6261 ± 0.0087** | **0.4089 ± 0.0184** |

### HET-FiLM ablation

Five variants isolate individual components of HET-FiLM, each run with the
same 10 seeds × 3 folds protocol:

| Variant | What it removes | Effect |
|---|---|---|
| **−text** (`us_hetfilm_abl_notext_3fold.pbs`) | Drops the prospectus text channel entirely (numerical features only) | Ranking (AUC/AP) significantly degrades in every fold (p ≤ 10⁻³ in F2 & F3); no systematic effect on weight regression. |
| **−trajectory** (`us_hetfilm_abl_notraj_3fold.pbs`) | Drops `--use_edge_trajectory` entirely | +0.038 to +0.088 MAE across all three folds (p ≤ 5·10⁻⁶). The dominant ablation — trajectory conditioning is the single largest contributor. |
| **static w** (`us_hetfilm_abl_wonly_3fold.pbs`) | Replaces GRU over `(w, Δw, π)` with a static 1-d current-weight vector (no recurrence, no Δw channel) | +0.007 to +0.012 MAE across folds; occasional catastrophic seed divergence. |
| **additive concat** (`us_hetfilm_abl_wcat_3fold.pbs`) | Same static 1-d input as above, combined via additive concat instead of FiLM | +0.008 to +0.010 MAE; FiLM significantly beats additive concat in every fold. |
| **edge weighting** (`us_hetfilm_abl_ew_3fold.pbs`) | Replaces trajectory FiLM with plain HGT+EW scalar edge weighting (no trajectory encoding) | Significantly worse on MAE (p ≤ 10⁻³ in F1 & F3). |

Full per-fold means, standard deviations and paired *t*-tests are produced
by `scripts/analysis/parse_3fold.py`.

## Method summary

HET-FiLM is a dynamic heterogeneous graph model for new-edge prediction
on fund–stock graphs. The two methodological components:

1. **Per-edge-trajectory FiLM modulation.** For every persistent edge in
   a registry of past holdings, build a three-channel per-quarter sequence
   `(w_t, Δw_t, π_t)` — current weight, change against the fund's last
   observation of the same stock, and a binary presence indicator. Compress
   the sequence with a causal GRU into a 32-d edge embedding. Zero-
   initialised, edge-type-indexed FiLM heads produce per-edge γ and β that
   feature-wise linearly modulate the value projection carried along each
   edge in message passing:

   ```
   v′_j = v_j ⊙ (1 + γ_φ(h_e)) + β_φ(h_e)
   ```

2. **Persistent-edge registry with structured-zero encoding.** The registry
   is the union of all support-window edges and target-quarter query
   candidates. Absent quarters contribute structured zeros plus an
   explicit presence indicator — not dropped timesteps, not stale
   carry-forwards. This makes exits, re-entries and multi-period absences
   first-class temporal events.

Fund inputs concatenate a frozen 1024-d prospectus-strategy embedding
with the fund's 11-d numerical features; cold-start funds receive a zero
text vector. Two-stage training: Stage 1 fits the encoder by BCE link
prediction; Stage 2 warm-starts from the Stage-1 optimum and continues to
fine-tune the full model (encoder + MLP weight head) under Huber loss in
`log(1+y)` space at half the Stage-1 learning rate under a plateau scheduler.

### Where HET-FiLM is implemented

| Component | Code |
|---|---|
| Type-indexed attention encoder | `HGT`, `HGTConv` in `core/models/HGT.py` |
| Edge-trajectory encoder (causal GRU over `(w, Δw, π)`) | `EdgeTrajectoryEncoder` in `core/models/edge_trajectory.py` |
| Per-edge FiLM heads producing γ, β | `EdgeTrajectoryFiLM` in `core/models/edge_trajectory.py` |
| FiLM applied to value projections during message passing | `HGTConv.message` in `core/models/HGT.py` |
| Wiring + two-stage training | `MultiTaskEdgePredictor` in `core/models/multitask_edge.py` |
| Prospectus-numerical concat fusion | `ProspectusTextFusion` in `core/models/prospectus_fusion.py` |
| Model assembly from CLI flags | `scripts/run/run_model.py` |

The 3-fold HET-FiLM configuration uses `--model HGT+` (the attention
encoder key) + `--use_prospectus --prospectus_fusion_mode concat`
+ `--use_edge_trajectory --edge_trajectory_dim 32`. The three temporal
knobs that distinguish HET-FiLM from the HGT+ baseline are set via
environment variables: `HGT_NO_TEMPORAL_RESIDUAL=1`,
`HGT_NO_TEMPORAL_POS_EMB=1`, `HGT_TEMPORAL_ATTN_SCALE_HEAD=1`. See
`configs/us/us_hetfilm_3fold.pbs` for the exact invocation.

## Repository layout

```
hetfilm/
├── core/                    # Python package: models, data loaders, trainer, losses
│   ├── args_model.py        # CLI flags
│   ├── data/                # FundsEdgeWeightDataset (+ CasMLN, unified-time variants)
│   ├── models/              # Baselines + HET-FiLM (start at HGT.py + edge_trajectory.py)
│   ├── trainer/             # Two-stage trainer
│   └── evaluation_metrics.py
├── scripts/
│   ├── run/                 # Entry points (run_model.py + wrappers)
│   ├── data_building/       # Preprocessing: US graph + text pipelines
│   ├── analysis/            # parse_3fold.py + other aggregators
│   ├── heterformer/         # Heterformer-specific Stage 1 / Stage 2 evaluators
│   └── download_data.sh     # Fetch OneDrive payload → $DATA_ROOT
├── configs/us/              # 3-fold PBS jobs (12 baselines + HET-FiLM + 5 ablations)
├── third_party/
│   ├── heterformer_src/     # KDD 2023 Heterformer, pruned
│   └── SE-HTGNN/            # SE-HTGNN model/ + LLM feature tensors
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Reproducibility notes

- **Data payload lives on OneDrive, not GitHub**, because the largest
  files (graph pickle + US prospectus embeddings) exceed GitHub's 100 MB
  per-file hard limit and the WRDS-derived US graph pickle carries
  redistribution constraints. See `DATA.md` for the manifest.
- **Ten random seeds per configuration** (42–51). Every 3-fold PBS is a
  `-J 42-51%5` array (10 subjobs, 5 concurrent). The SKIP guard makes
  resubmits idempotent — a fresh submission only trains seeds whose
  results JSON does not already exist.
- **HET-FiLM uses `--prospectus_fusion_mode concat`** for the 3-fold
  protocol — the text channel is identical across every model so the
  comparison isolates graph-side mechanisms.
- **Heterformer** requires a five-step pipeline (`build → pretrain_p →
  pretrain_s → train → stage2`) per fold; all five PBS files are under
  `configs/us/` with the `us_heterformer_*_3fold.pbs` naming.
- **Aggregation**: `scripts/analysis/parse_3fold.py` walks
  `logs/*/fold{1,2,3}/seed_{42..51}/hgt_plus_edge_weight_results.json`
  and produces `results_3fold_perfold.csv` + `results_3fold_summary.csv`.

## Third-party code

- `third_party/heterformer_src/` — lightly pruned copy of the official
  Heterformer implementation (Jin et al., "Heterformer: Transformer-based
  Deep Node Representation Learning on Heterogeneous Text-Rich Networks,"
  KDD 2023).
- `third_party/SE-HTGNN/` — LLM-enhanced SE-HTGNN backbone (`model/`) and
  the LLaMA-3-8B per-node-type feature tensors used by the SEHTGNN_LLM
  branch of `core/models/load_model.py`.

## Citing

If you use this code, please cite the paper (BibTeX placeholder — will
be updated on acceptance):

```bibtex
@misc{liu2026hetfilm,
  author       = {Liu, Jie},
  title        = {HET-FiLM: Edge-Trajectory-Conditioned Modulation for
                  Initiation-Weight Prediction on Dynamic Heterogeneous
                  Mutual-Fund Graphs},
  year         = {2026},
  howpublished = {\url{https://github.com/Jie1466803079/HET-FiLM-3fold}},
  note         = {Preprint; code and 3-fold CV protocol}
}
```

## Contact

Issues and questions: please open a GitHub issue on this repository.
Private contact via the email address on the author's GitHub profile.

## License

MIT for original code. Third-party code retains its upstream license
(see `third_party/heterformer_src/README.md` and
`third_party/SE-HTGNN/README.md`). Data payload on OneDrive is
distributed under the terms of the researcher's WRDS/CRSP subscription
and SEC EDGAR's public-filing status, for academic reproducibility only.
