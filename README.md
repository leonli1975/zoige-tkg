# Zoige bird–powerline conflict temporal knowledge graph: replication package

This repository contains the derived, de-identified data and Python analysis code for the manuscript:

> **Assessing bird–powerline conflict in the Zoige alpine wetland: a knowledge-graph approach under data scarcity**  
> Yong Liu, Lijuan Yao, Guocai Li

It reproduces the graph constructed from operational records and published ecological surveys, the chronological link-prediction experiments, trivial baselines, matched enrichment comparison, leave-one-line-out evaluation, species-label permutation null, per-target-entity confidence intervals, and hyperparameter validation sweeps.

## Repository contents

```
.
├── README.md
├── LICENSE                 # CC BY 4.0 for derived data/code; raw records restricted
├── CITATION.cff
├── requirements.txt
├── src/
│   ├── kg_data.py          # de-identified KG construction and tensor expansion
│   ├── tkg_embedding.py    # TComplEx implementation
│   └── baselines.py        # ComplEx, DistMult, TuckER-T and ablations
├── cluster/
│   ├── experiments_revision.py     # main protocol: paired tests, enriched vs base, LOO
│   ├── hyperparam_sweep.py         # 2022-validation dimension/epoch sweep
│   ├── permutation_null.py         # species-label permutation null
│   ├── entity_type_ci.py           # per-target MRR/Hits CIs
│   ├── replication_icews.py        # ICEWS14 boundary test (raw ICEWS data not bundled)
│   ├── revision_results.json
│   ├── hyperparam_sweep_results.json
│   ├── permutation_null_results.json
│   ├── entity_type_ci_results.json
│   └── replication_results.json
├── data/
│   └── derived/
│       ├── entities.csv            # 101 entities with class and provenance
│       ├── relations.csv           # 35 relations with facts/tensor-entry counts
│       ├── kg_facts.csv            # 1,187 de-identified graph facts
│       ├── line_features.csv       # 12-dim full and planning-time line vectors
│       └── annual_faults.csv       # line-year aggregated, de-identified fault table
├── figures/
│   ├── fig3_baselines.png
│   ├── fig4_threats.png
│   ├── fig5_trend.png
│   ├── fig6_multihop.png
│   ├── fig_null_mrr.png
│   └── fig_hyperparam_validation.png
└── scripts/
    ├── export_derived_tables.py    # regenerate data/derived/*.csv
    └── plot_figures.py             # regenerate the two result figures from JSON
```

## Environment and installation

Tested with Python 3.12 and NumPy/Matplotlib. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Reproduction commands

Run from the repository root:

```bash
# 1. Regenerate derived CSV tables (optional; data/derived is included)
python scripts/export_derived_tables.py

# 2. Main protocol experiments (chronological test, trivial baselines,
#    matched enrichment comparison, leave-one-line-out)
python cluster/experiments_revision.py

# 3. Validation-split hyperparameter sweep (d and epochs; 3 seeds)
python cluster/hyperparam_sweep.py

# 4. Species-label permutation null (N = 10,000)
python cluster/permutation_null.py --n-perm 10000

# 5. Per-target-entity MRR/Hits with bootstrap and Wilson CIs
python cluster/entity_type_ci.py

# 6. Figures
python scripts/plot_figures.py
```

Approximate runtimes on a modern laptop: `permutation_null.py` about 40 s; `entity_type_ci.py` about 30 s; `hyperparam_sweep.py` a few minutes (8 workers); `experiments_revision.py` several minutes.

### ICEWS14 boundary test (optional)

The ICEWS14 benchmark is not redistributed here (standard external dataset). To reproduce `cluster/replication_results.json`, place `icews14_train.txt` and `icews14_test.txt` at `/tmp/opencode/` as expected by `cluster/replication_icews.py`, then run:

```bash
python cluster/replication_icews.py
```

The existing `cluster/replication_results.json` records the reported ICEWS14 proxy result (2,035 test queries; ComplEx−TComplEx mean per-query difference +0.036, Wilcoxon p<0.0001).

## Data provenance and claim limits

- **Operational fault and mitigation records** come from the State Grid Zoige Bird Protection and Power Line Safety Project (2017–2024). Raw records contain grid-operational information and are **not** publicly redistributed; only derived, de-identified, aggregated tables are included (`data/derived/annual_faults.csv`).
- **Published ecological priors** come from the cited Zoige reserve survey and regional avian surveys/trait literature; `data/derived/entities.csv` and `relations.csv` document the provenance class of every entity and relation (OPS, SURV, SURV/DER, DER, STUDY).
- The graph contains **101 entities, 35 relations, 1,187 distinct facts** (3,110 timestamped tensor entries after year allocation).
- **No independent external species- or line-level validation dataset was available**; all internal holds are explicitly identified as internal (chronological test, leave-one-line-out, ICEWS14 regime boundary test). Threat scores are model-derived ecological–behavioural proximity rankings, not calibrated risk probabilities, and the threat list is offered as a within-system hypothesis for future fieldwork.
- The 2017–2019 system-level fault log records 62 trips; 48 (77.4%) are line-attributed in the annual table and 14 (22.6%) lack line attribution and are excluded. No monthly/seasonal/per-event line-level series is present in the available operator export.

## Key result summaries in `cluster/`

- `revision_results.json`: main baseline/paired-test, matched enrichment, and leave-one-line-out results.
- `hyperparam_sweep_results.json`: 2022-validation and test MRR over `d ∈ {32,64,128,256}` and `epochs ∈ {25,50,100,200}`, 3 seeds (validation MRR 0.8316–0.8305 across dimension and 0.8305–0.8298 across epochs; no monotonic gain).
- `permutation_null_results.json`: species-label permutation null (N=10,000): null mean 0.6009, SD 0.0205, 95% interval [0.5628, 0.6425]; observed fixed-seed MRR 0.7943; empirical p=1/10,001; z=9.45.
- `entity_type_ci_results.json`: per-target-type MRR/Hits@k with bootstrap/Wilson CIs (bird n=17 MRR 0.725 [0.578, 0.863]; power line n=210 MRR 0.462 [0.419, 0.507]).
- `replication_results.json`: ICEWS14 boundary-test summary.

## Code snapshot

This package corresponds to the AEER manuscript revision of December 2026. If you upload this directory to GitHub, update the commit hash cited in the manuscript Appendix A.9 (and Data availability statement) to the new repository commit.

## Contact

Corresponding author: Guocai Li, College of Electrical Engineering, Sichuan University — `liguocai@scu.edu.cn`.
