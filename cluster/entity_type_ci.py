#!/usr/bin/env python3
"""Per-target-entity-type MRR/Hits@k with bootstrap and Wilson CIs (AEER)."""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from math import sqrt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)

from src.kg_data import (build_temporal_kg, enrich_kg, build_id_mappings,
                         build_tensor_data, BIRD_SPECIES, POWER_LINES, MEASURES)
from src.tkg_embedding import TComplEx
import experiments_revision as er


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    half = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [max(0.0, center-half), min(1.0, center+half)]


def bootstrap_mean_ci(values, n_boot=10000, seed=0):
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(seed)
    n = len(values)
    idx = rng.randint(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    kg = enrich_kg(build_temporal_kg())
    e2i, r2i, i2e, i2r = build_id_mappings(kg)
    ts, _, _ = build_tensor_data(kg, e2i, r2i)
    arr = np.array(ts, dtype=np.int64)
    train, test = er.split(arr)
    n_e, n_r = len(e2i), len(r2i)

    np.random.seed(42)
    model = TComplEx(n_e, n_r, 8, dim=128, lr=0.1,
                     negative_samples=10, reg_lambda=0.001)
    model.fit(train, epochs=100, batch_size=512, verbose=False, margin=1.0)
    ranks = er.ranks_pool(model, test, set(train), np.arange(n_e))
    rr = 1.0 / ranks

    # target classes
    bird = {e2i[k] for k in BIRD_SPECIES if k in e2i}
    line = {e2i[k] for k in POWER_LINES if k in e2i}
    measure = {e2i[k] for k in MEASURES if k in e2i}
    fault = {idx for idx, name in i2e.items()
             if name in ('fault_body_shorting','fault_droppings_flashover',
                         'fault_nest_shorting','fault_perching',
                         'fault_flocking','fault_behavior_tracking')}

    def cls_of(tid):
        if tid in bird: return 'Bird species'
        if tid in line: return 'Power line'
        if tid in measure: return 'Mitigation measure'
        if tid in fault: return 'Fault/target node'
        return 'Habitat/elevation/context/attribute'

    rows = []
    for i, (h, r, t, tau) in enumerate(test):
        tid = int(t)
        rows.append({
            'h': i2e[int(h)], 'r': i2r[int(r)], 't': i2e[tid], 'tau': int(tau),
            'target_class': cls_of(tid), 'rank': int(ranks[i]), 'rr': float(rr[i])
        })

    classes = ['Bird species', 'Power line', 'Mitigation measure',
               'Fault/target node', 'Habitat/elevation/context/attribute']
    out = {'model': 'TComplEx d=128 epochs=100 seed=42',
           'bootstrap_resamples': 10000, 'bootstrap_seed': 0,
           'overall_mrr': float(rr.mean()), 'n_test': int(len(test)),
           'classes': {}, 'rows': rows}
    for c in classes:
        vals = np.array([r['rr'] for r in rows if r['target_class'] == c])
        rks = np.array([r['rank'] for r in rows if r['target_class'] == c])
        n = len(vals)
        if n == 0:
            continue
        ci = bootstrap_mean_ci(vals, 10000, 0)
        hits = {}
        for k in (1, 3, 10):
            kk = int(np.sum(rks <= k))
            hits[f'Hits@{k}'] = {'value': float(kk/n), 'k': kk,
                                 'ci': wilson(kk, n)}
        out['classes'][c] = {
            'n': n,
            'MRR': float(vals.mean()),
            'MRR_ci': list(ci),
            **hits
        }
    # specific paired difference bird-line bootstrap on rr values? document
    bird_rr = np.array([r['rr'] for r in rows if r['target_class']=='Bird species'])
    line_rr = np.array([r['rr'] for r in rows if r['target_class']=='Power line'])
    out['MRR_difference_bird_minus_line'] = {
        'value': float(bird_rr.mean() - line_rr.mean()),
        'note': 'difference of unpaired group means; group-level bootstrap CI reported below',
    }
    rng = np.random.RandomState(0)
    diffs = []
    for _ in range(10000):
        b = rng.choice(bird_rr, len(bird_rr), replace=True)
        l = rng.choice(line_rr, len(line_rr), replace=True)
        diffs.append(b.mean() - l.mean())
    out['MRR_difference_bird_minus_line']['ci'] = [float(np.percentile(diffs,2.5)), float(np.percentile(diffs,97.5))]

    with open(os.path.join(HERE, 'entity_type_ci_results.json'), 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out['classes'], indent=2))
    print('diff', out['MRR_difference_bird_minus_line'])
    print('overall', out['overall_mrr'])

if __name__ == '__main__':
    main()
