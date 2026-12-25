# How to reproduce the 3-fold results

Every row of the headline 3-fold table and every variant of the HET-FiLM
ablation has an exact PBS script in `configs/us/`. Each script loops
seeds 42–51 across the three folds and writes per-seed JSON results
under `logs/${PBS_JOBNAME}/fold${FOLD}/seed_<N>/hgt_plus_edge_weight_results.json`.
Aggregation into the per-fold + summary CSVs is done by
`scripts/analysis/parse_3fold.py`.

**Prerequisites for every run:**

```bash
export REPO_ROOT=$PWD
export DATA_ROOT=/path/to/downloaded/data          # from scripts/download_data.sh
export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"
```

## 12-baseline 3-fold comparison

| Model                  | Script                                        |
|------------------------|-----------------------------------------------|
| GCN                    | `configs/us/us_gcn_3fold.pbs`                 |
| GAT                    | `configs/us/us_gat_3fold.pbs`                 |
| R-GCN                  | `configs/us/us_rgcn_3fold.pbs`                |
| HAN                    | `configs/us/us_han_3fold.pbs`                 |
| DySAT                  | `configs/us/us_dysat_3fold.pbs`               |
| HTGNN                  | `configs/us/us_htgnn_3fold.pbs`               |
| SE-HTGNN               | `configs/us/us_sehtgnn_3fold.pbs`             |
| DHGAS                  | `configs/us/us_dhspace_3fold.pbs` + search    |
| CasMLN                 | `configs/us/us_cmln_3fold.pbs`                |
| HGT+ (RTE)             | `configs/us/us_hgtplus_3fold.pbs`             |
| TAPE (DeBERTa + LoRA)  | `configs/us/us_tape_3fold.pbs`                |
| Heterformer (BERT)     | `configs/us/us_heterformer_{build,pretrain_p,pretrain_s,train,stage2}_3fold.pbs` |
| **HET-FiLM**           | `configs/us/us_hetfilm_3fold.pbs`             |

Submit each model across the three folds:

```bash
for MODEL in gcn gat rgcn han dysat htgnn sehtgnn dhspace cmln hgtplus tape hetfilm; do
  for FOLD in 1 2 3; do
    qsub -v FOLD=$FOLD configs/us/us_${MODEL}_3fold.pbs
  done
done
```

### DHGAS — architecture search + training

DHGAS requires a two-stage flow: first search for the architecture per
fold, then train on the discovered architecture:

```bash
# Step 1: NAS search (per fold)
JID=$(qsub -v FOLD=1 configs/us/us_dhspace_search_3fold.pbs)
# Step 2: train on discovered architecture, with dependency
qsub -W depend=afterok:$JID -v FOLD=1 configs/us/us_dhspace_3fold.pbs
```

### Heterformer — five-step pipeline per fold

```bash
# Step 1: build per-fold TSVs and metadata
JID1=$(qsub -v FOLD=1 configs/us/us_heterformer_build_3fold.pbs)
# Step 2 & 3: pretrain the two side-task encoders
JID2=$(qsub -W depend=afterok:$JID1 -v FOLD=1 configs/us/us_heterformer_pretrain_p_3fold.pbs)
JID3=$(qsub -W depend=afterok:$JID1 -v FOLD=1 configs/us/us_heterformer_pretrain_s_3fold.pbs)
# Step 4: main link-prediction training
JID4=$(qsub -W depend=afterok:$JID2:$JID3 -v FOLD=1 configs/us/us_heterformer_train_3fold.pbs)
# Step 5: Stage-2 fine-tune evaluation
qsub -W depend=afterok:$JID4 -v FOLD=1 configs/us/us_heterformer_stage2_3fold.pbs
```

## HET-FiLM ablation

Five variants, same protocol as the main HET-FiLM runs:

| Variant                   | Script                                                   |
|---------------------------|----------------------------------------------------------|
| −text (no prospectus)     | `configs/us/us_hetfilm_abl_notext_3fold.pbs`             |
| −trajectory conditioning  | `configs/us/us_hetfilm_abl_notraj_3fold.pbs`             |
| static w (no GRU, no Δw)  | `configs/us/us_hetfilm_abl_wonly_3fold.pbs`              |
| additive concat (vs FiLM) | `configs/us/us_hetfilm_abl_wcat_3fold.pbs`               |
| edge weighting            | `configs/us/us_hetfilm_abl_ew_3fold.pbs`                 |

Submit each ablation across the three folds in the same way as the
baselines.

## Aggregation

Once all runs produce JSON results, aggregate into per-fold and
cross-fold CSVs:

```bash
python scripts/analysis/parse_3fold.py \
    --root logs \
    --out_dir logs
```

This produces `logs/results_3fold_perfold.csv` (one row per
(model, fold)) and `logs/results_3fold_summary.csv` (one row per model,
mean ± std across the three per-fold means — the standard k-fold
uncertainty view).

## Running a single seed for a smoke test

```bash
export FUNDS_GRAPH_PKL=$DATA_ROOT/us/graph.pkl
export TEST_END_Q=48               # fold 1
export HGT_NO_TEMPORAL_RESIDUAL=1
export HGT_NO_TEMPORAL_POS_EMB=1
export HGT_TEMPORAL_ATTN_SCALE_HEAD=1

python scripts/run/run_model_casmln_neg.py \
    --model HGT+ --dataset Funds \
    --task link_weight_multitask_new_twostage \
    --device cuda --seed 42 \
    --time_window 8 --neg_sampling_ratio 1.0 \
    --hid_dim 64 --n_heads 4 --n_layers 2 \
    --lr 0.001 --wd 0.0 \
    --max_epochs 20 --patience 10 \
    --use_joint_losses --use_amp 0 \
    --stage1_monitor auc \
    --use_prospectus \
    --prospectus_emb_path "$DATA_ROOT/us/prospectus_embeddings.h5" \
    --prospectus_fusion_mode concat \
    --no_modality_dropout --risk_weight 0.0 \
    --numerical_dim 11 --no_phase_scheduler --no_staleness \
    --use_edge_trajectory --edge_trajectory_dim 32 \
    --log_dir logs/smoke_hetfilm_fold1_s42
```

## Data reconstruction from raw sources

If you have WRDS/CRSP + SEC EDGAR access and want to rebuild the US
graph from scratch instead of downloading the pkl:

```bash
python scripts/data_building/us/Building_graph_v3_preprocessed.py
python scripts/data_building/us/add_market_val_to_graphs_fixed.py
```

Text pipeline:

```bash
# US 485BPOS → OpenAI text-embedding-3-large → carry-forward H5
python scripts/data_building/text_us/download_all_485bpos.py
python scripts/data_building/text_us/extract_485bpos_sections_v2.py
python scripts/data_building/text_us/postprocess_v2_extraction.py
python scripts/data_building/text_us/encode_prospectus_openai.py
python scripts/data_building/text_us/rebuild_prospectus_h5_report_anchored.py --anchor_policy carry
```

All of these read `${DATA_ROOT}` and produce artefacts in
`${DATA_ROOT}/us/`.
