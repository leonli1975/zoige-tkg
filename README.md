# Zoige Bird-Powerline Temporal Knowledge Graph

A temporal knowledge graph encoding bird species, power-line infrastructure, protective measures, and their interactions in the Zoige Wetland, Sichuan, China (2017–2024).

## Overview

| Property | Value |
|----------|-------|
| Entities | 101 |
| Relations | 35 |
| Temporal snapshots | 8 (2017–2024) |
| Basic triples | 1,187 |
| Temporal triples (with time) | 3,110 |
| Domain | Bird–powerline conflict risk assessment |

## Data Files

| File | Format | Description |
|------|--------|-------------|
| `data/triples_basic.csv` | CSV | Core knowledge graph triples (1,187) |
| `data/triples_enriched.csv` | CSV | Enriched KG with literature-injected triples |
| `data/triples.json` | JSON | Enriched KG in JSON format |
| `data/triples_tensor.npz` | NumPy | Tensor triples (h, r, t, τ) for ML models |
| `data/entities.csv` | CSV | Entity catalogue (101 entities) |
| `data/relations.csv` | CSV | Relation catalogue (35 relations) |
| `data/id_mappings.json` | JSON | Entity and relation integer ID mappings |

## Entity Types

| Type | Count | Examples |
|------|:-----:|----------|
| Bird species | 20 | 大鵟, 草原雕, 黑颈鹤, 高山兀鹫 |
| Power lines | 11 | 若真线, 阿吉线, 黑上线 |
| Measures | 8 | 动态防鸟刺, 仿生人工鸟巢, 绝缘包裹 |
| Fault types | 4 | 鸟粪污闪, 鸟巢短路, 鸟体短接, 鸟啄 |
| Habitat/terrain | 22 | 高寒草甸, 湿地, 林地 |
| External threats | 4 | 气候变化, 治理工程, 风电开发 |

## Data Sources

- Power-grid fault records (若尔盖 110 kV lines, 2017–2024)
- Four peer-reviewed avian biodiversity surveys (Sichuan region)
- Project deployment reports (measure deployment records, 2020–2023)
- Literature-derived enrichment triples

## Usage

### Loading the data
```python
import csv, json, numpy as np

# Load triples
with open('data/triples_enriched.csv') as f:
    reader = csv.DictReader(f)
    triples = list(reader)
print(f"Loaded {len(triples)} triples")

# Load tensor for ML
tensor = np.load('data/triples_tensor.npz')
print(f"Tensor: heads={tensor['heads'].shape}, timestamps={tensor['timestamps'].shape}")

# Load ID mappings
with open('data/id_mappings.json') as f:
    mappings = json.load(f)
print(f"Entities: {len(mappings['entity_to_id'])}, Relations: {len(mappings['relation_to_id'])}")
```

### Running validation
```bash
cd code
python validate.py
```

## Citation

If you use this dataset, please cite:

```
Li, G. et al. (2026). A temporal knowledge graph of bird–powerline conflict risk
in the Zoige Wetland: construction, validation, and potential applications.
Data in Brief.
```

## License

CC BY 4.0
