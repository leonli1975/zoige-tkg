#!/usr/bin/env python3
"""Validation-split hyperparameter sensitivity sweep for AEER (TComplEx).

Dimension sweep: d in {32,64,128,256} at epochs=100.
Epoch sweep: epochs in {25,50,100,200} at d=128.
2022 validation split (timestamp index 5) used for tuning; 2023-2024 test split
is evaluated for reporting only and is never used to select hyperparameters.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, json, time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from src.kg_data import (build_temporal_kg, enrich_kg, build_id_mappings, build_tensor_data)
from src.tkg_embedding import TComplEx
import experiments_revision as er

KG = enrich_kg(build_temporal_kg())
E2I, R2I, I2E, I2R = build_id_mappings(KG)
TS, _, _ = build_tensor_data(KG, E2I, R2I)
ARR = np.array(TS, dtype=np.int64)
TRAIN = [tuple(map(int, x)) for x in ARR[ARR[:,3] <= 4]]
VAL = [tuple(map(int, x)) for x in ARR[ARR[:,3] == 5]]
TEST = [tuple(map(int, x)) for x in ARR[ARR[:,3] >= 6]]
N_E, N_R = len(E2I), len(R2I)
TF = set(TRAIN)


def metrics(model, queries):
    ranks = er.ranks_pool(model, queries, TF, np.arange(N_E))
    return {
        'MRR': float(np.mean(1.0 / ranks)),
        'Hits@1': float(np.mean(ranks <= 1)),
        'Hits@3': float(np.mean(ranks <= 3)),
        'Hits@10': float(np.mean(ranks <= 10)),
    }


def run(args):
    d, epochs, seed = args
    np.random.seed(seed)
    m = TComplEx(N_E, N_R, 8, dim=d, lr=0.1,
                 negative_samples=10, reg_lambda=0.001)
    m.fit(TRAIN, epochs=epochs, batch_size=512, verbose=False, margin=1.0)
    out = {'d': d, 'epochs': epochs, 'seed': seed,
           'validation': metrics(m, VAL), 'test': metrics(m, TEST)}
    return out


def load_jobs():
    jobs = []
    # dimension sweep at 100 epochs
    for d in (32, 64, 128, 256):
        for seed in (0, 1, 2):
            jobs.append((d, 100, seed))
    # epoch sweep at d=128 (exclude duplicate d=128, epochs=100)
    for epochs in (25, 50, 100, 200):
        if epochs == 100:
            continue
        for seed in (0, 1, 2):
            jobs.append((128, epochs, seed))
    return jobs


def summarize(rows, key):
    groups = {}
    for row in rows:
        k = row[key]
        groups.setdefault(k, {'validation': [], 'test': []})
        groups[k]['validation'].append(row['validation'])
        groups[k]['test'].append(row['test'])
    out = {}
    for k, vals in sorted(groups.items()):
        summary = {}
        for split in ('validation', 'test'):
            summary[split] = {}
            for metric in ('MRR', 'Hits@1', 'Hits@3', 'Hits@10'):
                xs = np.array([v[metric] for v in vals[split]])
                summary[split][metric] = {'mean': float(xs.mean()), 'sd': float(xs.std(ddof=1))}
        out[str(k)] = summary
    return out


def main():
    jobs = load_jobs()
    t0 = time.time()
    with Pool(8) as pool:
        rows = list(pool.imap_unordered(run, jobs))
        # progress optional
    rows.sort(key=lambda r: (r['d'], r['epochs'], r['seed']))
    out = {
        'protocol': {
            'model': 'TComplEx',
            'train_years': '2017-2021', 'validation_years': '2022',
            'test_years': '2023-2024',
            'n_train': len(TRAIN), 'n_val': len(VAL), 'n_test': len(TEST),
            'seeds': [0, 1, 2], 'epochs': 100, 'dim': 128,
            'param_formula': '2*d*(101 entities + 35 relations + 8 timestamps)',
        },
        'rows': rows,
        'by_dim': summarize([r for r in rows if r['epochs'] == 100], 'd'),
        'by_epochs': summarize([r for r in rows if r['d'] == 128], 'epochs'),
        'elapsed_sec': time.time() - t0,
    }
    with open(os.path.join(HERE, 'hyperparam_sweep_results.json'), 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({'by_dim': out['by_dim'], 'by_epochs': out['by_epochs'],
                      'elapsed_sec': out['elapsed_sec']}, indent=2))
    print('wrote cluster/hyperparam_sweep_results.json')

if __name__ == '__main__':
    main()
