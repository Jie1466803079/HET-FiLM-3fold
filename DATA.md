# Data payload

The training pipelines expect the following files under `$DATA_ROOT/`.
They are hosted on **OneDrive UNSW** (rather than in this repository)
because they exceed GitHub's 100 MB per-file limit and, in the case of
the US graph pickle, carry WRDS/CRSP redistribution constraints that
make a public code host inappropriate.

**Access:** the OneDrive share URLs are listed in
`scripts/data_manifest.txt`. Download either through the OneDrive web
UI (click each URL, click Download) or programmatically via
`scripts/download_data.sh`.

## File manifest

| Path (under `$DATA_ROOT`)                       | Size    | Contents                                                                 |
|-------------------------------------------------|---------|--------------------------------------------------------------------------|
| `us/graph.pkl`                                  | 250 MB  | US heterogeneous graph, 65 quarters 2005Q3–2021Q3, from CRSP MFDB + Compustat + SEC EDGAR |
| `us/prospectus_embeddings.h5`                   | 4.0 GB  | 3,166 funds × up to 65 quarters × 1024-d, OpenAI text-embedding-3-large on 485BPOS strategy sections, report-anchored with carry-forward |
| `us/sehtgnn_llm_features.pt`                    | 36 KB   | LLaMA-3-8B per-node-type embeddings for SE-HTGNN                        |
| `us/tape/ta.h5`, `us/tape/p.h5`, `us/tape/e.h5` | 3 × ~1 GB | TAPE 3-channel DeBERTa-base + LoRA embeddings, 768-d per channel      |
| `us/heterformer_3fold/fold{1,2,3}_...`          | ~5 GB   | Heterformer per-fold pretrain data + checkpoints (`pretrain_dir/`, `ckpt/`) |

Total payload: **~10 GB** on top of the US graph + text.

## Provenance

### US graph pickle

Built from the **CRSP Survivor-Bias-Free US Mutual Fund Holdings**
database (WRDS-licensed) and the **CRSP Monthly Stock File**, with SEC
EDGAR 485BPOS filings supplying the fund–CIK mapping. Each fund–quarter
in the pickle carries an 11-dim fund characteristic vector (fund age,
expense ratio, TNA, portfolio herfindahl, etc.) and each stock–quarter
carries a 15-dim vector (momentum, reversal, idiosyncratic volatility
and Yeo–Johnson-transformed size/turnover).

Fund-quarter cells with any missing feature are dropped during graph
construction. The universe is domestic diversified actively managed
equity funds; management-company nodes (fund–by-company edges) are
included as a third node type.

**Redistribution note.** The graph pickle is a derived artefact of
WRDS-licensed CRSP data. It is hosted alongside this code purely for
academic reproducibility. Downstream users who do not have a WRDS/CRSP
entitlement should treat the pickle as research-use-only and must not
redistribute it further.

### US prospectus embeddings

Sourced from SEC EDGAR **485BPOS** post-effective-amendment filings
(2005Q1 through 2021Q4). For each fund–quarter, the *Principal
Investment Strategies* section is extracted with a multi-stage
regex + heading pattern extractor, then encoded with OpenAI's
`text-embedding-3-large` (1024-d output).

Report anchoring: each fund–quarter cell inherits the most recent
prospectus whose effective date ≤ quarter end. Cells fall into three
coverage states — fresh, carry-forward, and cold-start. Cold-start
funds are encoded as a zero vector so the text channel contributes no
noise for those funds.

The HET-FiLM mechanism is encoder-agnostic. Any strong frozen
general-purpose text encoder with sufficient dimensionality would fit
the same role; `text-embedding-3-large` is used here for its
established general-purpose quality.

### SE-HTGNN LLM features

The 36 KB `.pt` file stores type-level LLaMA-3-8B embeddings that the
SE-HTGNN baseline uses in its `LLM4init` layer. It was generated once
from short type descriptions and does not depend on any panel state.

### Heterformer per-fold assets

The Heterformer pipeline (`us_heterformer_*_3fold.pbs`) requires
build-time artefacts under `${DATA_ROOT}/us/heterformer_3fold/`:

| Path                         | Content                                        |
|------------------------------|------------------------------------------------|
| `fold{FOLD}_...test/`        | Per-fold TSVs and metadata built from the US graph |
| `pretrain_dir/`              | Auxiliary MF embeddings for `publisher` / `shelves` tasks |
| `ckpt/`                      | Heterformer main checkpoint (produced by `us_heterformer_train_3fold.pbs`) |

The build step (`us_heterformer_build_3fold.pbs`) generates everything
needed except the final `ckpt/`, which comes from training.

## Rebuilding from raw sources

Users with WRDS + SEC EDGAR + OpenAI API access can regenerate every
artefact above from `scripts/data_building/`. See `HOW_TO_REPRODUCE.md`.

## Long-term archival note

OneDrive UNSW links depend on the author's UNSW account remaining
active. If you need a citation-stable copy — for example when citing
this data from a later paper — mirror the same files to Zenodo
(free, 50 GB per record, permanent DOI) or UNSWorks (UNSW's
institutional repository). No code changes are required; just update
`scripts/data_manifest.txt` with the mirror URLs.

## Ethics and licensing

- **US graph + embeddings** — derivative of WRDS/CRSP subscription data
  and public SEC EDGAR filings, distributed for academic reproducibility.
- **Third-party checkpoints** — Heterformer checkpoints inherit their
  upstream licence (see `third_party/heterformer_src/README.md`).
- **No PII, no confidential holdings** — every source is either
  regulator-mandated public disclosure (SEC EDGAR) or WRDS-mediated
  academic research access (CRSP).
