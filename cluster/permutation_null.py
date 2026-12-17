#!/usr/bin/env python3
"""Species-label permutation null for the AEER threat-ranking MRR.

A trained primary TComplEx model is held fixed. For each of N permutations,
a random bijection of the 20 bird-species labels is applied to every species
occurrence in the held-out test quadruples; the same candidate pool and
filtered-ranking protocol are retained. The null MRR distribution is compared
with the observed MRR via the empirical one-sided p-value.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, json, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.kg_data import (build_temporal_kg, enrich_kg, build_id_mappings,
                         build_tensor_data, BIRD_SPECIES)
from src.tkg_embedding import TComplEx
import experiments_revision as er

KG = enrich_kg(build_temporal_kg())
E2I, R2I, I2E, I2R = build_id_mappings(KG)
TS, _, _ = build_tensor_data(KG, E2I, R2I)
ARR = np.array(TS, dtype=np.int64)
TRAIN, TEST = er.split(ARR)
TRAIN_FILTER = set(TRAIN)
SPECIES_NAMES = list(BIRD_SPECIES.keys())
SPECIES_IDS = [E2I[n] for n in SPECIES_NAMES]
SPECIES_SET = set(SPECIES_IDS)
N_E, N_R = len(E2I), len(R2I)


def build_rank_tables(model):
    """Precompute filtered-rank lookup for every relevant query context."""
    contexts = {}
    # contexts whose head is a species: (species, r, tau), all 20 species for every (r,tau) seen with species head
    rt_pairs = set()
    for h, r, t, tau in TEST:
        if int(h) in SPECIES_SET:
            rt_pairs.add((int(r), int(tau)))
    # also include contexts for tail-species queries where head is non-species
    for h, r, t, tau in TEST:
        if int(h) not in SPECIES_SET:
            contexts[(int(h), int(r), int(tau))] = None
    for h in SPECIES_IDS:
        for r, tau in rt_pairs:
            contexts[(int(h), int(r), int(tau))] = None
    # batch score all contexts over all candidate tails
    keys = list(contexts.keys())
    n_e = N_E
    candidates = np.arange(n_e, dtype=np.int64)
    rank_tables = {}
    for h, r, tau in keys:
        h_vec = np.full(n_e, h, dtype=np.int64)
        r_vec = np.full(n_e, r, dtype=np.int64)
        t_vec = candidates
        tau_vec = np.full(n_e, tau, dtype=np.int64)
        scores = model._scores_batch(h_vec, r_vec, t_vec, tau_vec)
        known = np.array([(h, r, int(c), tau) in TRAIN_FILTER for c in candidates], dtype=bool)
        # for target k, all known candidates except k are masked; rank = 1 + count(non-known cand != k with score > score[k])
        # note k itself is never counted as greater than itself
        ranks = np.empty(n_e, dtype=np.int32)
        nonknown = ~known
        for k in range(n_e):
            mask = nonknown.copy()
            mask[k] = False
            ranks[k] = 1 + int(np.sum(scores[mask] > scores[k]))
        rank_tables[(h, r, tau)] = ranks
    return rank_tables


def mrr_for_perm(rank_tables, mapping):
    rr = []
    for h, r, t, tau in TEST:
        h = int(h); r = int(r); t = int(t); tau = int(tau)
        hp = int(mapping.get(h, h))
        tp = int(mapping.get(t, t))
        rank = int(rank_tables[(hp, r, tau)][tp])
        rr.append(1.0 / rank)
    return float(np.mean(rr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--perm-seed", type=int, default=2026)
    ap.add_argument("--out", default=os.path.join(HERE, "permutation_null_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    np.random.seed(args.model_seed)
    model = TComplEx(N_E, N_R, 8, dim=128, lr=0.1,
                     negative_samples=10, reg_lambda=0.001)
    model.fit(TRAIN, epochs=100, batch_size=512, verbose=False, margin=1.0)
    print(f"trained primary model in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    tables = build_rank_tables(model)
    print(f"precomputed {len(tables)} rank tables in {time.time()-t1:.1f}s", flush=True)

    identity = {i: i for i in SPECIES_IDS}
    observed = mrr_for_perm(tables, identity)
    # verify against direct ranks_pool
    direct_ranks = er.ranks_pool(model, TEST, TRAIN_FILTER, np.arange(N_E))
    direct_mrr = float(np.mean(1.0 / direct_ranks))
    print(f"observed table MRR={observed:.6f} direct MRR={direct_mrr:.6f}", flush=True)

    rng = np.random.RandomState(args.perm_seed)
    vals = np.empty(args.n_perm, dtype=float)
    t2 = time.time()
    for i in range(args.n_perm):
        perm = rng.permutation(SPECIES_IDS)
        mapping = {int(SPECIES_IDS[j]): int(perm[j]) for j in range(len(SPECIES_IDS))}
        vals[i] = mrr_for_perm(tables, mapping)
    elapsed_perm = time.time() - t2
    vals.sort()
    summary = {
        "n_perm": args.n_perm,
        "observed_mrr": observed,
        "direct_observed_mrr": direct_mrr,
        "null_mean": float(vals.mean()),
        "null_sd": float(vals.std(ddof=1)),
        "null_ci95_lo": float(np.percentile(vals, 2.5)),
        "null_ci95_hi": float(np.percentile(vals, 97.5)),
        "null_min": float(vals.min()),
        "null_max": float(vals.max()),
        "empirical_p_one_sided": float((1 + np.sum(vals >= observed)) / (args.n_perm + 1)),
        "z_score": float((observed - vals.mean()) / vals.std(ddof=1)) if vals.std(ddof=1) > 0 else None,
        "model": "TComplEx d=128 epochs=100 model_seed=0",
        "permutation": "consistent bijection of 20 bird-species labels in held-out test quadruples; trained model fixed; same candidate pool and filtered ranking",
        "perm_seed": args.perm_seed,
        "elapsed_sec": time.time() - t0,
        "perm_elapsed_sec": elapsed_perm,
    }
    out = {"summary": summary, "null_mrr": [float(x) for x in vals]}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2), flush=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
