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
10 seeds per fold). HET-FiLM wins every metric × fold cell (15/15); the
cross-fold summary below is the simplest view.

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

## License

MIT for original code. Third-party code retains its upstream license
(see `third_party/heterformer_src/README.md` and
`third_party/SE-HTGNN/README.md`). Data payload on OneDrive is
distributed under the terms of the researcher's WRDS/CRSP subscription
and SEC EDGAR's public-filing status, for academic reproducibility only.
