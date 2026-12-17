#!/usr/bin/env python3
"""Revision experiments for the JETAI (cluster/) submission.

Addresses ARS peer-review P0 items:
  P0-1  Feature leakage: leave-one-line-out with PLANNING-TIME features only
        (nest_rate, artificial_nests, activity zeroed) vs full features.
  P0-2  Paired significance: per-query bootstrap CI + Wilcoxon signed-rank
        (a) ComplEx vs TComplEx  (b) enriched vs base graph on a common query set.
  P0-3  Trivial baselines: global frequency and per-relation co-occurrence,
        filtered MRR over the test set.
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.kg_data import (
    build_temporal_kg, enrich_kg, build_id_mappings, build_tensor_data, N_TIMESTAMPS,
    POWER_LINES, LINE_ELEVATION, BIRD_SPECIES, MEASURES,
)
from src.tkg_embedding import TComplEx
from src.baselines import ComplEx, DistMult, TuckERT


# ---------------------------------------------------------------- evaluation
def ranks_pool(model, queries, train_filter, pool):
    """Filtered per-query ranks, candidate set restricted to `pool`."""
    pool = np.asarray(pool, dtype=np.int64)
    ranks = []
    for (h, r, t, tau) in queries:
        h_vec = np.full(len(pool), h, dtype=np.int64)
        t_vec = pool
        r_vec = np.full(len(pool), r, dtype=np.int64)
        tau_vec = np.full(len(pool), tau, dtype=np.int64)
        scores = model._scores_batch(h_vec, r_vec, t_vec, tau_vec)
        if train_filter is not None:
            for j, cand in enumerate(pool):
                if cand != t and (h, r, cand, tau) in train_filter:
                    scores[j] = -1e10
        rank = 1 + int(np.sum(scores > scores[np.where(pool == t)[0][0]]))
        ranks.append(rank)
    return np.array(ranks)


def metrics_from_ranks(ranks):
    ranks = np.asarray(ranks, dtype=float)
    return {
        "MRR": float(np.mean(1.0 / ranks)),
        "Hits@1": float(np.mean(ranks <= 1)),
        "Hits@10": float(np.mean(ranks <= 10)),
        "MeanRank": float(np.mean(ranks)),
        "n": int(len(ranks)),
    }


def split(ts, train_max=4, test_min=6):
    train = [(int(h), int(r), int(t), int(tau)) for h, r, t, tau in ts if tau <= train_max]
    test = [(int(h), int(r), int(t), int(tau)) for h, r, t, tau in ts if tau >= test_min]
    return train, test


# ---------------------------------------------------------------- trivial baselines
def trivial_baselines(train, test, train_filter, n_e):
    # global frequency of tail entity
    gf = np.zeros(n_e)
    for (_, _, t, _) in train:
        gf[t] += 1
    # per-relation co-occurrence counts
    cooc = {}
    for (_, r, t, _) in train:
        cooc[(r, t)] = cooc.get((r, t), 0) + 1
    ranks_gf, ranks_co = [], []
    for (h, r, t, tau) in test:
        sc_gf = gf.copy()
        sc_co = np.array([cooc.get((r, cand), 0) for cand in range(n_e)], dtype=float)
        if train_filter is not None:
            for cand in range(n_e):
                if cand != t and (h, r, cand, tau) in train_filter:
                    sc_gf[cand] = -1e10
                    sc_co[cand] = -1e10
        ranks_gf.append(1 + int(np.sum(sc_gf > sc_gf[t])))
        ranks_co.append(1 + int(np.sum(sc_co > sc_co[t])))
    return np.array(ranks_gf), np.array(ranks_co)


# ---------------------------------------------------------------- stats
def wilcoxon(d):
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return {"p": 1.0, "n": 0, "W": 0.0}
    absd = np.abs(d)
    order = np.argsort(absd)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and absd[order[j]] == absd[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    W = ranks[d > 0].sum()
    # normal approximation with tie correction
    mean = n * (n + 1) / 4.0
    # tie correction
    from collections import Counter
    cnt = Counter(absd)
    tie = sum(v * (v - 1) * (v + 1) for v in cnt.values())
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0 - tie / 48.0)
    if sd == 0:
        return {"p": 1.0, "n": n, "W": float(W)}
    z = (W - mean) / sd
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    return {"p": float(p), "n": n, "W": float(W), "z": float(z)}


def bootstrap_mean_diff_ci(a, b, n_boot=10000, alpha=0.05, seed=0):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    rng = np.random.RandomState(seed)
    n = len(d)
    diffs = rng.choice(d, size=(n_boot, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    frac_pos = float(np.mean(diffs > 0))
    return {"mean_diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "frac_boot_positive": frac_pos, "n_queries": n}


# ---------------------------------------------------------------- features (inductive)
def build_features(e2i, i2e):
    n_e = len(e2i)
    F = 12
    feat = np.zeros((n_e, F))
    line_names = {n for n in i2e.values() if n.startswith('line_')}
    for eid, name in i2e.items():
        if name in line_names:
            info = POWER_LINES.get(name, {})
            v = info.get('voltage', 10)
            if v == 110: feat[eid, 0] = 1
            elif v == 35: feat[eid, 1] = 1
            else: feat[eid, 2] = 1
            feat[eid, 3] = min(info.get('poles', 0) / 300.0, 1.0)
            feat[eid, 4] = min(info.get('length_km', 0) / 100.0, 1.0)
            feat[eid, 5] = info.get('nest_rate', 0.0)          # LEAK dim
            if name in ('line_aji', 'line_ruozhen', 'line_ruotang'):
                feat[eid, 6] = 1
            if name in ('line_ruozhen', 'line_heize', 'line_ruoa'):
                feat[eid, 7] = 1
            elev = LINE_ELEVATION.get(name, 'elev_mid')
            if 'mid' in elev: feat[eid, 8] = 1
            elif 'high' in elev: feat[eid, 9] = 1
            if info.get('artificial_nests', 0) > 0:
                feat[eid, 10] = 1                               # LEAK dim
            if info.get('activity', 0) > 0:
                feat[eid, 11] = info['activity'] / 5.0          # LEAK dim
        elif name in BIRD_SPECIES:
            info = BIRD_SPECIES[name]
            if info.get('class') == 'I': feat[eid, 0] = 1
            elif info.get('class') == 'II': feat[eid, 1] = 1
            bs = info.get('body_size', '')
            if bs == 'large': feat[eid, 2] = 1
            elif bs == 'medium': feat[eid, 3] = 1
            hab = info.get('habitat', '')
            if hab == 'wetland': feat[eid, 4] = 1
            elif hab == 'grassland': feat[eid, 5] = 1
            elif hab == 'mountain': feat[eid, 6] = 1
            res = info.get('residency', '')
            if res == 'resident': feat[eid, 7] = 1
            elif res == 'summer_visitor': feat[eid, 8] = 1
            feat[eid, 9] = 0.5
        elif name in MEASURES:
            info = MEASURES[name]
            tp = info.get('type', '')
            if tp == 'physical_barrier': feat[eid, 0] = 1
            elif tp == 'deterrent': feat[eid, 1] = 1
            elif tp == 'attractant': feat[eid, 2] = 1
            feat[eid, 3] = 0.5
    norms = np.linalg.norm(feat, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    return feat / norms


def planning_features(feat, e2i, i2e):
    """Zero the observation-period dims (nest_rate=5, artificial_nests=10, activity=11)
    for line entities, then renormalize those rows."""
    out = feat.copy()
    line_ids = [eid for eid, n in i2e.items() if n.startswith('line_')]
    for eid in line_ids:
        out[eid, 5] = 0.0
        out[eid, 10] = 0.0
        out[eid, 11] = 0.0
        n = np.linalg.norm(out[eid])
        if n > 1e-8:
            out[eid] /= n
    return out


class InductiveTComplEx:
    """Faithful copy of src.inductive_tkg.InductiveTComplEx with a seed parameter."""

    def __init__(self, n_entities, n_relations, n_timestamps, entity_features,
                 unseen_mask, dim=128, lr=0.1, reg_lambda=0.001,
                 negative_samples=10, feat_align_weight=0.5, seed=42):
        self.n_e = n_entities; self.n_r = n_relations; self.n_t = n_timestamps
        self.dim = dim; self.lr = lr; self.reg_lambda = reg_lambda; self.neg = negative_samples
        self.feat_align_weight = feat_align_weight
        self.unseen = unseen_mask.astype(bool)
        self.seen = ~self.unseen
        rng = np.random.RandomState(seed)
        scale = 0.5 / np.sqrt(dim)
        self.E_re = rng.randn(n_entities, dim) * scale
        self.E_im = rng.randn(n_entities, dim) * scale
        self.R_re = rng.randn(n_relations, dim) * scale
        self.R_im = rng.randn(n_relations, dim) * scale
        self.T_re = rng.randn(n_timestamps, dim) * scale * 0.5
        self.T_im = rng.randn(n_timestamps, dim) * scale * 0.5
        self.attr = entity_features.astype(np.float32)
        F = entity_features.shape[1]
        self.W_re = rng.randn(F, dim) * 0.05
        self.W_im = rng.randn(F, dim) * 0.05
        self.b_re = np.zeros(dim); self.b_im = np.zeros(dim)
        from collections import defaultdict
        self._g2 = defaultdict(lambda: np.zeros(1))

    def _ensure_g2(self, name, shape):
        if self._g2[name].shape != shape:
            self._g2[name] = np.zeros(shape)
        return self._g2[name]

    def _adagrad(self, name, grad, param):
        g2 = self._ensure_g2(name, grad.shape)
        g2 += grad ** 2
        return self.lr * grad / (np.sqrt(g2) + 1e-8)

    def get_embedding_batch(self, eids):
        re_out = self.E_re[eids].copy()
        im_out = self.E_im[eids].copy()
        u = eids[self.unseen[eids]]
        if len(u) > 0:
            feat = self.attr[u]
            re_out[self.unseen[eids]] = feat @ self.W_re + self.b_re
            im_out[self.unseen[eids]] = feat @ self.W_im + self.b_im
        return re_out, im_out

    def _scores_batch(self, h_vec, r_vec, t_vec, tau_vec):
        Eh_re, Eh_im = self.get_embedding_batch(h_vec)
        Et_re, Et_im = self.get_embedding_batch(t_vec)
        Rr = self.R_re[r_vec] + self.T_re[tau_vec]
        Ri = self.R_im[r_vec] + self.T_im[tau_vec]
        HR_re = Eh_re * Rr - Eh_im * Ri
        HR_im = Eh_re * Ri + Eh_im * Rr
        return np.sum(HR_re * Et_re + HR_im * Et_im, axis=1)

    def fit(self, triples, epochs=100, batch_size=512, margin=1.0, verbose=False):
        triples = np.array(triples, dtype=np.int64)
        n_train = len(triples)
        tail_counts = np.bincount(triples[:, 2], minlength=self.n_e)
        tail_prob = (tail_counts.astype(float) + 1) ** 0.75
        tail_prob /= tail_prob.sum()
        for epoch in range(epochs):
            perm = np.random.permutation(n_train)
            for start in range(0, n_train, batch_size):
                idx = perm[start:start + batch_size]
                B = len(idx)
                h, r, t, tau = triples[idx].T
                pos = self._scores_batch(h, r, t, tau)
                neg_t = np.random.choice(self.n_e, size=B * self.neg, p=tail_prob)
                neg_h = np.tile(h, self.neg); neg_r = np.tile(r, self.neg)
                neg_tau = np.tile(tau, self.neg)
                neg_scores = self._scores_batch(neg_h, neg_r, neg_t, neg_tau)
                pos_rep = np.repeat(pos, self.neg)
                hinge = np.maximum(0, margin + neg_scores - pos_rep)
                active = hinge > 0
                if active.any():
                    act_idx = np.where(active)[0]
                    pos_ids = act_idx // self.neg
                    neg_t_act = neg_t[act_idx]
                    h_p, r_p, t_p = h[pos_ids], r[pos_ids], t[pos_ids]
                    tau_p = tau[pos_ids]
                    h_n = neg_h[act_idx]; r_n = neg_r[act_idx]; tau_n = neg_tau[act_idx]
                    dE_re = np.zeros_like(self.E_re); dE_im = np.zeros_like(self.E_im)
                    dR_re = np.zeros_like(self.R_re); dR_im = np.zeros_like(self.R_im)
                    dT_re = np.zeros_like(self.T_re); dT_im = np.zeros_like(self.T_im)
                    dW_re = np.zeros_like(self.W_re); dW_im = np.zeros_like(self.W_im)
                    db_re = np.zeros_like(self.b_re); db_im = np.zeros_like(self.b_im)
                    self._acc_grad(h_p, r_p, t_p, tau_p, -1.0, dE_re, dE_im, dR_re, dR_im,
                                   dT_re, dT_im, dW_re, dW_im, db_re, db_im)
                    self._acc_grad(h_n, r_n, neg_t_act, tau_n, +1.0, dE_re, dE_im, dR_re,
                                   dR_im, dT_re, dT_im, dW_re, dW_im, db_re, db_im)
                    self.E_re -= self._adagrad("Er", dE_re / B + self.reg_lambda * self.E_re, self.E_re)
                    self.E_im -= self._adagrad("Ei", dE_im / B + self.reg_lambda * self.E_im, self.E_im)
                    self.R_re -= self._adagrad("Rr", dR_re / B + self.reg_lambda * self.R_re, self.R_re)
                    self.R_im -= self._adagrad("Ri", dR_im / B + self.reg_lambda * self.R_im, self.R_im)
                    self.T_re -= self._adagrad("Tr", dT_re / B + self.reg_lambda * self.T_re, self.T_re)
                    self.T_im -= self._adagrad("Ti", dT_im / B + self.reg_lambda * self.T_im, self.T_im)
                    self.W_re -= self._adagrad("Wr", dW_re / B + self.reg_lambda * self.W_re, self.W_re)
                    self.W_im -= self._adagrad("Wi", dW_im / B + self.reg_lambda * self.W_im, self.W_im)
                    self.b_re -= self._adagrad("br", db_re / B + self.reg_lambda * self.b_re, self.b_re)
                    self.b_im -= self._adagrad("bi", db_im / B + self.reg_lambda * self.b_im, self.b_im)
            if self.feat_align_weight > 0:
                seen_e = np.where(self.seen)[0]
                if len(seen_e) > 0:
                    Fs = self.attr[seen_e]
                    pred_re = Fs @ self.W_re + self.b_re
                    pred_im = Fs @ self.W_im + self.b_im
                    diff_re = pred_re - self.E_re[seen_e]
                    diff_im = pred_im - self.E_im[seen_e]
                    Ns = len(seen_e)
                    dWr = 2 * Fs.T @ diff_re / Ns
                    dWi = 2 * Fs.T @ diff_im / Ns
                    dbr = 2 * diff_re.mean(axis=0)
                    dbi = 2 * diff_im.mean(axis=0)
                    self.W_re -= self._adagrad("Wr", self.feat_align_weight * dWr + self.reg_lambda * self.W_re, self.W_re)
                    self.W_im -= self._adagrad("Wi", self.feat_align_weight * dWi + self.reg_lambda * self.W_im, self.W_im)
                    self.b_re -= self._adagrad("br", self.feat_align_weight * dbr + self.reg_lambda * self.b_re, self.b_re)
                    self.b_im -= self._adagrad("bi", self.feat_align_weight * dbi + self.reg_lambda * self.b_im, self.b_im)
        return {"loss": []}

    def _acc_grad(self, h_vec, r_vec, t_vec, tau_vec, g, dE_re, dE_im, dR_re, dR_im,
                  dT_re, dT_im, dW_re, dW_im, db_re, db_im):
        Eh_re, Eh_im = self.get_embedding_batch(h_vec)
        Et_re, Et_im = self.get_embedding_batch(t_vec)
        Rr = self.R_re[r_vec] + self.T_re[tau_vec]
        Ri = self.R_im[r_vec] + self.T_im[tau_vec]
        HR_re = Eh_re * Rr - Eh_im * Ri
        HR_im = Eh_re * Ri + Eh_im * Rr
        dEh_re = g * (Rr * Et_re + Ri * Et_im)
        dEh_im = g * (-Ri * Et_re + Rr * Et_im)
        dEt_re = g * HR_re; dEt_im = g * HR_im
        dr = g * (Eh_re * Et_re + Eh_im * Et_im)
        di = g * (Eh_re * Et_im - Eh_im * Et_re)
        h_unseen = self.unseen[h_vec]; t_unseen = self.unseen[t_vec]
        if (~h_unseen).any():
            np.add.at(dE_re, h_vec[~h_unseen], dEh_re[~h_unseen])
            np.add.at(dE_im, h_vec[~h_unseen], dEh_im[~h_unseen])
        if (~t_unseen).any():
            np.add.at(dE_re, t_vec[~t_unseen], dEt_re[~t_unseen])
            np.add.at(dE_im, t_vec[~t_unseen], dEt_im[~t_unseen])
        if h_unseen.any():
            fh = self.attr[h_vec[h_unseen]]
            dW_re += fh.T @ dEh_re[h_unseen]; dW_im += fh.T @ dEh_im[h_unseen]
            db_re += dEh_re[h_unseen].sum(axis=0); db_im += dEh_im[h_unseen].sum(axis=0)
        if t_unseen.any():
            ft = self.attr[t_vec[t_unseen]]
            dW_re += ft.T @ dEt_re[t_unseen]; dW_im += ft.T @ dEt_im[t_unseen]
            db_re += dEt_re[t_unseen].sum(axis=0); db_im += dEt_im[t_unseen].sum(axis=0)
        np.add.at(dR_re, r_vec, dr); np.add.at(dR_im, r_vec, di)
        np.add.at(dT_re, tau_vec, dr); np.add.at(dT_im, tau_vec, di)

    def evaluate_link_prediction(self, test_triples, train_filter):
        triples = np.array(test_triples, dtype=np.int64)
        n_test = len(triples)
        if n_test == 0:
            return {"MRR": 0, "Hits@1": 0, "Hits@3": 0, "Hits@10": 0, "MeanRank": 0}
        ranks = []
        for i in range(n_test):
            h, r, t, tau = triples[i]
            hi, ri, ti, ti_i = int(h), int(r), int(t), int(tau)
            h_vec = np.full(self.n_e, hi, dtype=np.int64)
            t_vec = np.arange(self.n_e, dtype=np.int64)
            r_vec = np.full(self.n_e, ri, dtype=np.int64)
            tau_vec = np.full(self.n_e, ti_i, dtype=np.int64)
            scores = self._scores_batch(h_vec, r_vec, t_vec, tau_vec)
            if train_filter is not None:
                for cand in range(self.n_e):
                    if cand != ti and (hi, ri, cand, ti_i) in train_filter:
                        scores[cand] = -1e10
            ranks.append(1 + np.sum(scores > scores[ti]))
        ranks = np.array(ranks)
        return {"MRR": float(np.mean(1.0 / ranks)), "Hits@1": float(np.mean(ranks <= 1)),
                "Hits@3": float(np.mean(ranks <= 3)), "Hits@10": float(np.mean(ranks <= 10)),
                "MeanRank": float(np.mean(ranks))}


def main():
    out = {}

    # ---------------------------------------------------------------- enriched graph
    kg_e = enrich_kg(build_temporal_kg())
    e2i_e, r2i_e, i2e_e, i2r_e = build_id_mappings(kg_e)
    ts_e, _, _ = build_tensor_data(kg_e, e2i_e, r2i_e)
    arr_e = np.array(ts_e, dtype=np.int64)
    n_e, n_r = len(e2i_e), len(r2i_e)
    train_e, test_e = split(arr_e)
    tf_e = set(train_e)
    print(f"[enriched] entities={n_e} relations={n_r} train={len(train_e)} test={len(test_e)}",
          flush=True)
    out["enriched"] = {"entities": n_e, "relations": n_r,
                       "train": len(train_e), "test": len(test_e)}

    # ---------------------------------------------------------------- base graph
    kg_b = build_temporal_kg()
    e2i_b, r2i_b, i2e_b, i2r_b = build_id_mappings(kg_b)
    ts_b, _, _ = build_tensor_data(kg_b, e2i_b, r2i_b)
    arr_b = np.array(ts_b, dtype=np.int64)
    n_e_b, n_r_b = len(e2i_b), len(r2i_b)
    train_b, test_b = split(arr_b)
    tf_b = set(train_b)
    print(f"[base] entities={n_e_b} relations={n_r_b} train={len(train_b)} test={len(test_b)}",
          flush=True)
    out["base"] = {"entities": n_e_b, "relations": n_r_b,
                   "train": len(train_b), "test": len(test_b)}

    # ================================================================ P0-3 trivial baselines
    t0 = time.time()
    ranks_gf, ranks_co = trivial_baselines(train_e, test_e, tf_e, n_e)
    out["trivial_baselines"] = {
        "global_frequency": metrics_from_ranks(ranks_gf),
        "cooccurrence": metrics_from_ranks(ranks_co),
    }
    print(f"[P0-3] trivial baselines done {time.time()-t0:.0f}s: "
          f"gf MRR={out['trivial_baselines']['global_frequency']['MRR']:.3f} "
          f"co MRR={out['trivial_baselines']['cooccurrence']['MRR']:.3f}", flush=True)

    # ================================================================ P0-2a TComplEx vs ComplEx
    t0 = time.time()
    m_tc = TComplEx(n_e, n_r, N_TIMESTAMPS, dim=128, lr=0.1, negative_samples=10, reg_lambda=0.001)
    m_tc.fit(train_e, epochs=100, batch_size=512, verbose=False)
    r_tc = ranks_pool(m_tc, test_e, tf_e, np.arange(n_e))
    rr_tc = 1.0 / r_tc
    m_cp = ComplEx(n_e, n_r, N_TIMESTAMPS, dim=128, lr=0.1, negative_samples=10, reg_lambda=0.001)
    m_cp.fit(train_e, epochs=100, batch_size=512, margin=1.0, verbose=False)
    r_cp = ranks_pool(m_cp, test_e, tf_e, np.arange(n_e))
    rr_cp = 1.0 / r_cp
    stat_a = bootstrap_mean_diff_ci(rr_cp, rr_tc)  # ComplEx - TComplEx
    w_a = wilcoxon(rr_cp - rr_tc)
    out["paired_tcomplex_vs_complex"] = {
        "TComplEx": metrics_from_ranks(r_tc), "ComplEx": metrics_from_ranks(r_cp),
        "bootstrap_ComplEx_minus_TComplEx": stat_a, "wilcoxon": w_a,
    }
    print(f"[P0-2a] ComplEx-TComplEx mean_diff={stat_a['mean_diff']:+.4f} "
          f"CI=[{stat_a['ci_lo']:+.4f},{stat_a['ci_hi']:+.4f}] p={w_a['p']:.4f}", flush=True)

    # ================================================================ P0-2b base vs enriched (common queries)
    # map base test queries into enriched id space; candidate pool = base entities
    pool_enr = [e2i_e[i2e_b[i]] for i in range(n_e_b)]
    common_test_enr = []
    for (h, r, t, tau) in test_b:
        hh = e2i_e[i2e_b[h]]; rr = r2i_e[i2r_b[r]]; tt = e2i_e[i2e_b[t]]
        common_test_enr.append((hh, rr, tt, tau))
    # base model evaluated on its own test
    m_b = TComplEx(n_e_b, n_r_b, N_TIMESTAMPS, dim=128, lr=0.1, negative_samples=10, reg_lambda=0.001)
    m_b.fit(train_b, epochs=100, batch_size=512, verbose=False)
    r_b = ranks_pool(m_b, test_b, tf_b, np.arange(n_e_b))
    rr_b = 1.0 / r_b
    # enriched model evaluated on the same queries, restricted candidate pool
    m_e = TComplEx(n_e, n_r, N_TIMESTAMPS, dim=128, lr=0.1, negative_samples=10, reg_lambda=0.001)
    m_e.fit(train_e, epochs=100, batch_size=512, verbose=False)
    # filter only against base-entity candidates (already pooled)
    r_e_common = ranks_pool(m_e, common_test_enr, tf_e, pool_enr)
    rr_e = 1.0 / r_e_common
    stat_b = bootstrap_mean_diff_ci(rr_e, rr_b)  # enriched - base
    w_b = wilcoxon(rr_e - rr_b)
    out["paired_enriched_vs_base"] = {
        "base": metrics_from_ranks(r_b), "enriched_common": metrics_from_ranks(r_e_common),
        "bootstrap_enriched_minus_base": stat_b, "wilcoxon": w_b,
    }
    print(f"[P0-2b] enriched-base mean_diff={stat_b['mean_diff']:+.4f} "
          f"CI=[{stat_b['ci_lo']:+.4f},{stat_b['ci_hi']:+.4f}] p={w_b['p']:.4f}", flush=True)

    # ================================================================ P0-1 planning-time LOO
    feat_full = build_features(e2i_e, i2e_e)
    feat_plan = planning_features(feat_full, e2i_e, i2e_e)
    loo = {}
    for line_name in ("line_ruozhen", "line_aji", "line_ruotang"):
        u_id = e2i_e[line_name]
        umask = np.zeros(n_e, dtype=bool); umask[u_id] = True
        tr, te = [], []
        for (h, r, t, tau) in arr_e:
            if h == u_id or t == u_id:
                te.append((int(h), int(r), int(t), int(tau)))
            elif tau <= 4:
                tr.append((int(h), int(r), int(t), int(tau)))
        tf_l = set(tr)
        res = {"full": [], "planning": [], "n_test": len(te)}
        for feat_name, F in (("full", feat_full), ("planning", feat_plan)):
            for seed in (0, 1, 2):
                mm = InductiveTComplEx(n_e, n_r, N_TIMESTAMPS, F, umask,
                                       dim=128, lr=0.1, negative_samples=10,
                                       reg_lambda=0.001, feat_align_weight=0.5, seed=seed)
                mm.fit(tr, epochs=100, batch_size=512, margin=1.0, verbose=False)
                r = mm.evaluate_link_prediction(te, tf_l)
                res[feat_name].append(r["MRR"])
        res["full_mean"] = float(np.mean(res["full"])); res["full_std"] = float(np.std(res["full"]))
        res["planning_mean"] = float(np.mean(res["planning"])); res["planning_std"] = float(np.std(res["planning"]))
        loo[line_name] = res
        print(f"[P0-1] {line_name}: full={res['full_mean']:.3f}±{res['full_std']:.3f} "
              f"planning={res['planning_mean']:.3f}±{res['planning_std']:.3f}", flush=True)
    out["loo_planning_vs_full"] = loo

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "revision_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("WROTE revision_results.json", flush=True)


if __name__ == "__main__":
    main()
