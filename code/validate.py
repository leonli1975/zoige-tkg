"""Validate the Zoige Bird-Powerline TKG dataset."""
import csv
import json
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"

def validate():
    # Load CSV triples
    with open(DATA_DIR / "triples_enriched.csv") as f:
        triples = list(csv.DictReader(f))
    print(f"✓ triples_enriched.csv: {len(triples)} triples")

    # Load JSON triples
    with open(DATA_DIR / "triples.json") as f:
        triples_json = json.load(f)
    assert len(triples_json) == len(triples), f"Mismatch: CSV={len(triples)}, JSON={len(triples_json)}"
    print(f"✓ triples.json: {len(triples_json)} triples (matches CSV)")

    # Load tensor
    tensor = np.load(DATA_DIR / "triples_tensor.npz")
    n = tensor["heads"].shape[0]
    print(f"✓ triples_tensor.npz: {n} temporal triples")

    # Load mappings
    with open(DATA_DIR / "id_mappings.json") as f:
        mappings = json.load(f)
    n_entities = len(mappings["entity_to_id"])
    n_relations = len(mappings["relation_to_id"])
    print(f"✓ id_mappings.json: {n_entities} entities, {n_relations} relations")

    # Validate tensor IDs are in range
    assert tensor["heads"].max() < n_entities, f"Head ID out of range: {tensor['heads'].max()} >= {n_entities}"
    assert tensor["tails"].max() < n_entities, f"Tail ID out of range: {tensor['tails'].max()} >= {n_entities}"
    assert tensor["relations"].max() < n_relations, f"Relation ID out of range: {tensor['relations'].max()} >= {n_relations}"
    assert tensor["timestamps"].min() >= 0 and tensor["timestamps"].max() < 8, "Timestamp out of range [0, 8)"
    print("✓ All tensor IDs within valid range")

    # Check entity/relation counts
    csv_entities = set()
    for row in triples:
        csv_entities.add(row["subject"])
        csv_entities.add(row["object"])
    assert len(csv_entities) == n_entities, f"Entity count mismatch: CSV={len(csv_entities)}, mappings={n_entities}"
    print("✓ Entity count consistent across files")

    csv_relations = set(row["predicate"] for row in triples)
    assert len(csv_relations) == n_relations, f"Relation count mismatch: CSV={len(csv_relations)}, mappings={n_relations}"
    print("✓ Relation count consistent across files")

    print("\n=== All validations passed ===")

if __name__ == "__main__":
    validate()
