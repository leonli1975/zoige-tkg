#!/usr/bin/env python3
"""External-validity replication on a second graph (ICEWS14 subsample).

Tests whether the Zoige regime finding generalizes beyond a single domain graph:
  (1) architecture-indifference (TComplEx ~ ComplEx ~ DistMult ~ TuckER-T),
  (2) co-occurrence baseline already captures most of the signal,
on a ~100-entity temporal subgraph of a standard benchmark.

ICEWS14 is a global news-event graph; unlike Zoige it is hub-dominated, so it
cannot be trivially downsampled into a "small domain graph" (see the structural
note printed at runtime). We therefore snowball-sample a connected ~100-entity
community, cap the fact count for tractability, and bin time chronologically.
"""
import sys, os, json, time, random
import numpy as np
from collections import Counter, deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tkg_embedding import TComplEx
from src.baselines import ComplEx, DistMult, TuckERT

N_ENTITIES = 100
MAX_FACTS = 8000
N_BINS = 8
SEED = 42


def load_icews(files):
    facts = []
    for fn in files:
        for line in open(fn):
            p = line.strip().split("\t")
            if len(p) < 4:
                continue
            facts.append((int(p[0]), int(p[1]), int(p[2]), int(p[3])))
    return facts


def snowball(facts, n=N_ENTITIES, seed=SEED):
    adj = {}
    for h, r, t, s in facts:
        adj.setdefault(h, set()).add(t)
        adj.setdefault(t, set()).add(h)
    rng = random.Random(seed)
    nodes = list(adj.keys())
    seed_node = rng.choice(nodes)
    visited = {seed_node}
    frontier = deque([seed_node])
    while frontier and len(visited) < n:
        u = frontier.popleft()
        for v in adj.get(u, ()):
            if v not in visited:
                visited.add(v)
                frontier.append(v)
                if len(visited) >= n:
                    break
    return visited


def bin_time(times, n_bins=N_BINS):
    times = np.asarray(times, dtype=float)
    edges = np.quantile(times, np.linspace(0, 1, n_bins + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    return np.digitize(times, edges[1:])  # bins 0..n_bins-1


def main():
    out = {}
    facts = load_icews(["/tmp/opencode/icews14_train.txt",
                        "/tmp/opencode/icews14_test.txt"])

    # structural note: random vs snowball induced-subgraph density
    all_ents = set()
    for h, r, t, s in facts:
        all_ents.add(h); all_ents.add(t)
    rng = random.Random(SEED)
    random_ents = set(rng.sample(sorted(all_ents), N_ENTITIES))
    random_sub = [(h, r, t, s) for h, r, t, s in facts if h in random_ents and t in random_ents]
    out["structural_random100_facts"] = len(random_sub)
    out["structural_random100_relations"] = len(set(r for _, r, _, _ in random_sub))

    community = snowball(facts, N_ENTITIES, SEED)
    sub = [(h, r, t, s) for h, r, t, s in facts if h in community and t in community]
    out["structural_snowball100_facts"] = len(sub)
    out["structural_snowball100_relations"] = len(set(r for _, r, _, _ in sub))

    # cap for tractability
    if len(sub) > MAX_FACTS:
        sub = rng.sample(sub, MAX_FACTS)

    # reindex entities/relations to those actually present
    ents = set()
    for h, r, t, s in sub:
        ents.add(h); ents.add(t)
    ents = sorted(ents)
    rels = sorted(set(r for _, r, _, _ in sub))
    e2i = {e: i for i, e in enumerate(ents)}
    r2i = {r: i for i, r in enumerate(rels)}
    n_e, n_r = len(ents), len(rels)

    # time-bin and build quadruples
    times = [s for _, _, _, s in sub]
    bins = bin_time(times, N_BINS)
    quads = []
    for (h, r, t, s), tau in zip(sub, bins):
        quads.append((e2i[h], r2i[r], e2i[t], int(tau)))

    train = [q for q in quads if q[3] <= 4]
    test = [q for q in quads if q[3] >= 6]
    train_set = set(train)
    out["graph"] = {"entities": n_e, "relations": n_r,
                    "facts": len(quads), "train": len(train), "test": len(test)}

    print(f"[graph] entities={n_e} relations={n_r} facts={len(quads)} "
          f"train={len(train)} test={len(test)}", flush=True)

    # ---------------- evaluation helpers
    def ranks_pool(model, queries, tf, pool):
        pool = np.asarray(pool, dtype=np.int64)
        ranks = []
        for (h, r, t, tau) in queries:
            h_vec = np.full(len(pool), h, dtype=np.int64)
            t_vec = pool
            r_vec = np.full(len(pool), r, dtype=np.int64)
            tau_vec = np.full(len(pool), tau, dtype=np.int64)
            scores = model._scores_batch(h_vec, r_vec, t_vec, tau_vec)
            if tf is not None:
                for j, cand in enumerate(pool):
                    if cand != t and (h, r, cand, tau) in tf:
                        scores[j] = -1e10
            ranks.append(1 + int(np.sum(scores > scores[np.where(pool == t)[0][0]])))
        return np.array(ranks)

    def metrics(ranks):
        ranks = np.asarray(ranks, dtype=float)
        return {"MRR": float(np.mean(1.0 / ranks)),
                "Hits@1": float(np.mean(ranks <= 1)),
                "Hits@10": float(np.mean(ranks <= 10)),
                "n": int(len(ranks))}

    # trivial baselines
    gf = np.zeros(n_e)
    for (_, _, t, _) in train:
        gf[t] += 1
    cooc = {}
    for (_, r, t, _) in train:
        cooc[(r, t)] = cooc.get((r, t), 0) + 1
    ranks_gf, ranks_co = [], []
    for (h, r, t, tau) in test:
        sc_gf = gf.copy()
        sc_co = np.array([cooc.get((r, c), 0) for c in range(n_e)], dtype=float)
        if train_set is not None:
            for c in range(n_e):
                if c != t and (h, r, c, tau) in train_set:
                    sc_gf[c] = -1e10; sc_co[c] = -1e10
        ranks_gf.append(1 + int(np.sum(sc_gf > sc_gf[t])))
        ranks_co.append(1 + int(np.sum(sc_co > sc_co[t])))
    out["global_frequency"] = metrics(ranks_gf)
    out["cooccurrence"] = metrics(ranks_co)
    print(f"[baseline] gf MRR={out['global_frequency']['MRR']:.3f} "
          f"co MRR={out['cooccurrence']['MRR']:.3f}", flush=True)

    # models
    pool = np.arange(n_e)
    models = {
        "TComplEx": TComplEx(n_e, n_r, N_BINS, dim=128, lr=0.1, negative_samples=10, reg_lambda=0.001),
        "ComplEx": ComplEx(n_e, n_r, N_BINS, dim=128, lr=0.1, negative_samples=10, reg_lambda=0.001),
        "DistMult": DistMult(n_e, n_r, N_BINS, dim=128, lr=0.1, negative_samples=10, reg_lambda=0.001),
        "TuckER-T": TuckERT(n_e, n_r, N_BINS, dim=128, lr=0.1, negative_samples=10, reg_lambda=0.001),
    }
    rrs = {}
    for name, m in models.items():
        t0 = time.time()
        kw = dict(epochs=100, batch_size=512, verbose=False)
        if name != "TComplEx":
            kw["margin"] = 1.0
        m.fit(train, **kw)
        r = ranks_pool(m, test, train_set, pool)
        rrs[name] = 1.0 / r
        out[name] = metrics(r)
        print(f"[{name}] MRR={out[name]['MRR']:.3f} H@10={out[name]['Hits@10']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # paired test ComplEx vs TComplEx
    d = rrs["ComplEx"] - rrs["TComplEx"]
    from collections import Counter
    from math import erf, sqrt
    def wilcoxon(d):
        d = np.asarray(d, dtype=float); d = d[d != 0]
        n = len(d)
        if n == 0:
            return 1.0
        absd = np.abs(d); order = np.argsort(absd)
        ranks = np.empty(n)
        i = 0
        while i < n:
            j = i
            while j < n and absd[order[j]] == absd[order[i]]:
                j += 1
            ranks[order[i:j]] = (i + 1 + j) / 2.0
            i = j
        W = ranks[d > 0].sum()
        cnt = Counter(absd)
        tie = sum(v * (v - 1) * (v + 1) for v in cnt.values())
        sd = sqrt(n * (n + 1) * (2 * n + 1) / 24.0 - tie / 48.0)
        if sd == 0:
            return 1.0
        z = (W - n * (n + 1) / 4.0) / sd
        return 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))

    out["paired_ComplEx_minus_TComplEx"] = {
        "mean_diff": float(d.mean()),
        "wilcoxon_p": wilcoxon(d),
    }
    print(f"[paired] ComplEx-TComplEx mean_diff={d.mean():+.4f} "
          f"p={out['paired_ComplEx_minus_TComplEx']['wilcoxon_p']:.4f}", flush=True)

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "replication_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("WROTE replication_results.json", flush=True)


if __name__ == "__main__":
    main()
