#!/usr/bin/env python3
"""
rice_ensemble.py - an upgraded function model for rice genes: four models and a learned mix of them.

Uses rice_pipeline.py (same folder) as a library; it does not change it or any of its outputs. Every
file it writes goes to output/ensemble/ with names starting "ensemble_". Run it after the pipeline's
function step, from ~/rice_pipeline (it is slow: many hours; it resumes where it stopped):

    nohup python -u rice_ensemble.py > ensemble.log 2>&1 &
    tail -f ensemble.log
    (any rice_pipeline.py option works, e.g. --function-categories "drought,salt" --fn-trees 200;
     own options: --no-gnn, --gnn-seeds N, --inner-folds N, --no-hierarchy)

THE MODELS (one set per function category; keywords/papers are only the answers, never inputs)
  trees     the pipeline's model: gradient-boosted trees on all data types together
  formula   the unified score: one sub-model per data type gives each gene a sub-score; a learned
            weighted sum combines them (weights >= 0, so evidence can only raise a score):
                score = sigmoid(b + w1*z[co-expression] + w2*z[STRING] + w3*z[motifs] + ...)
            z = the sub-score on the log-odds scale, standardised; the weights in % are the recipe
  network   every data type as a gene-gene network (co-expression, each tissue, STRING, shared domains,
            TF-target links, BLAST relatives, chromosome neighbours, and similarity networks made from
            the OGR and ESM-2 embeddings, promoter motifs, GO/KEGG and gene structure). The labels spread
            along each network (random walk with restart); a gene's network score = the share of the
            studied genes reachable from it that are known for the category (so studied and unstudied
            genes are scored alike); a learned weighted sum (weights >= 0) combines the networks.
            A gene without data for a data type or network gets a neutral value there
  gnn       a graph neural network (SIGN-style message passing; numpy only, no GPU needed): every gene
            starts from its own data (every block that describes the gene itself, compressed to its main
            axes); the messages are that data averaged over each network's neighbours, 1 and 2 steps away.
            Each input (own data; each network and step) has its own small neural layer, and one output
            per category: all categories are learned together, so small categories borrow patterns from
            big ones. Labels are only the answers, never inputs. Adam, weighted log-loss, early stopping on
            held-out training genes, the mean of 5 networks (seeds). How much it relies on each network:
            the drop in AUPRC when that network's messages are scrambled (ensemble_gnn_importance.csv)
  ensemble  a learned mix of the four (weights >= 0), the final score

HOW IT IS TESTED (nested cross-validation, so no layer learns from the genes it is scored on)
  outer: one 5-fold split of the studied genes, shared by every category and stratified so that each
  fold holds about a fifth of every category's known genes. A held-out gene hides ALL its labels, so the
  GNN, which learns every category at once, never sees a test gene's answer for any category. (The
  trees are refitted in these folds, so their numbers can differ slightly from the pipeline's own
  function_validation.csv, which split each category on its own.) In each outer training set, an
  inner cross-validation gives out-of-fold scores of every model; the formula, network and mix weights
  are learned from those; then everything is refitted on the whole outer training set and scores the
  outer test genes. The same is done for the genes without a known relative and for the time split
  (papers up to the cut-off year -> genes first published later). Unstudied genes get the mean score
  of the five outer-fold models, so they are on the same scale as the cross-validated scores.
  CALLS use a local calibration: a score's PROBABILITY = the share of known examples among studied
  genes that scored about the same in testing (isotonic regression on the cross-validated scores).
  A call needs probability >= --call-precision (default 0.5; High >= 0.7). This is stricter than the
  pipeline's cumulative "precision in testing" (share known among all genes scoring at least as
  high), which is also reported. Guard: in each fold the mix is kept only if it ranks the training
  genes better than the trees alone (out of fold); otherwise that fold's ensemble is the trees. This
  protects against a bad mix but is no guarantee: compare the models per category in
  ensemble_summary.csv (Best_model) before choosing which calls to use.

OUTPUTS (output/ensemble/)
  ensemble_validation.csv   per category, test and model (trees, formula, network, gnn, ensemble):
                            AUROC, AUPRC, AUPRC / random, precision in the top 10
  ensemble_summary.csv      per category: the five models side by side, the best one, calls
  ensemble_formula.csv      the unified formula of every category: weight and % per data type, with
                            the sub-score mean and SD used to standardise
  ensemble_weights.csv      every learned weight: formula (data types), network (networks), mix (models)
  ensemble_calls.csv        one row per confident call: probability, how many of the four models agree,
                            each model's probability, the formula's breakdown in % per data type, the
                            network's breakdown, the share of each model
  ensemble_predictions.csv  per gene: the ensemble score per category and its calls
  ensemble_calls_by_model.csv        every model's own calls (trees, formula, network, gnn, ensemble)
  ensemble_probability_<model>.csv   per gene and category: that model's probability
  ensemble_agreement.csv             per category (and all): calls of each model, the genes called by
                                     exactly each combination of models, Cohen's kappa, Jaccard and
                                     Spearman between the models, how many models back each ensemble call
  ensemble_rules_on_known_genes.csv  precision and recall on the known genes (cross-validation, calibrated
                                     fold by fold) of each model and of consensus rules: any model, at
                                     least 2 / 3 of 4, all 4 models, and the ensemble
  ensemble_gnn_importance.csv        per category: AUPRC drop when the gene's own data or one network's
                                     messages are scrambled among held-out genes, and its % of all drops
  ensemble_gnn_training.csv          every GNN network trained: fold, seed, epochs, validation loss
  ensemble_hierarchy.csv             per general category: known genes from its own labels, added from the
                                     categories under it, and in total (see LABEL HIERARCHY)
  ensemble_folds.csv                 the outer fold of every studied gene (2026-11-20), so the second layer
                                     (rice_layer2.py: your combo rules on top of these scores) holds out the same genes

LABEL HIERARCHY (2026-11-19)
  The categories file (data/function_categories.tsv) can have a 'parent' column: drought -> abiotic stress
  (any), fungal disease -> disease resistance -> biotic stress (any), and so on. A gene known for a category
  is then also known for every category above it, whoever gave the label (keyword rules or the language
  model), so a general category always holds all the genes of the categories under it. Its first paper
  year (time split) is the earliest of them. --no-hierarchy turns this off.
  cache/                    finished categories and the GNN (a rerun with the same settings reuses them)
Draw them with:  Rscript rice_figures.R
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

__version__ = "2026-11-20"
ALPHA = 0.7       # random walk with restart: share of a gene's score that comes from its neighbours
ITERS = 20        # propagation steps
KNN = 30          # neighbours per gene in the similarity networks
L2 = 1e-3         # ridge penalty of the weight layers
ALL_BASE = ["trees", "formula", "network", "gnn"]
BASE = list(ALL_BASE)                     # the models in use (set_models: without gnn if --no-gnn)
MODELS = BASE + ["ensemble"]
LABEL = {"trees": "Trees", "formula": "Formula", "network": "Network", "gnn": "GNN", "ensemble": "Ensemble"}
NET_OF = {  # similarity networks made from the blocks that describe the gene itself
    "promoter motifs": ("motif similarity", ["motifs"]),
    "OGR DNA embedding": ("OGR similarity", ["ogr"]),
    "protein embedding": ("ESM-2 similarity", ["esm"]),
    "GO slim + KEGG": ("GO/KEGG similarity", ["go_slim", "kegg", "homolog"]),
    "gene/protein structure": ("structure similarity", ["structure", "protein_signals"]),
}


def set_models(use_gnn):
    global BASE, MODELS
    BASE = [m for m in ALL_BASE if use_gnn or m != "gnn"]
    MODELS = BASE + ["ensemble"]


def load_pipeline(path: Path):
    if not path.exists():
        sys.exit(f"ERROR: {path} not found - put rice_ensemble.py next to rice_pipeline.py "
                 "or give --pipeline /path/to/rice_pipeline.py")
    spec = importlib.util.spec_from_file_location("rice_pipeline", path)
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    return rp


# ------------------------------------------------------------------ small maths ---------------------
def read_hierarchy(path) -> dict:
    """child -> parent from the categories file's 'parent' column; {} for a file without one."""
    p = Path(path) if path else None
    out, head = {}, None
    if p is None or not p.exists():
        return out
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [x.strip() for x in line.split("\t")]
        if head is None:
            if parts[0].lower() == "category" and len(parts) > 1 and parts[1].lower() == "pattern":
                head = [x.lower() for x in parts]
                continue
            return out                               # no header line: the old format, no parents
        if "parent" in head:
            i = head.index("parent")
            if len(parts) > i and parts[i] and parts[i] != parts[0]:
                out[parts[0]] = parts[i]
    return out


def ancestors(c, parent_of) -> list:
    out, p = [], parent_of.get(c)
    while p and p not in out and p != c:
        out.append(p)
        p = parent_of.get(p)
    return out


def apply_hierarchy(labels, parent_of):
    """A gene known for a category is also known for every category above it. Changes labels in place;
    returns rows for ensemble_hierarchy.csv."""
    cols = set(labels.columns)
    yes = {c: pd.to_numeric(labels[c], errors="coerce").fillna(0).to_numpy() > 0
           for c in set(parent_of) | set(parent_of.values()) if c in cols}
    before = {c: int(v.sum()) for c, v in yes.items()}
    after = {c: v.copy() for c, v in yes.items()}
    for child in parent_of:
        if child not in yes:
            continue
        for anc in ancestors(child, parent_of):
            if anc in after:
                after[anc] |= yes[child]
    rows = []
    for c in after:
        added = int(after[c].sum()) - before[c]
        if added:          # the pipeline's tables are read as text: keep the column's own type
            one = "1" if pd.api.types.is_string_dtype(labels[c]) or labels[c].dtype == object else 1
            labels.loc[after[c] & ~yes[c], c] = one
        if any(p == c for p in parent_of.values()):
            rows.append({"Category": c, "Known_from_own_labels": before[c], "Added_from_categories_below": added,
                         "Known_in_total": int(after[c].sum()),
                         "Categories_below": "; ".join(k for k in parent_of if c in ancestors(k, parent_of))})
    return rows


def hierarchy_years(first_pos, parent_of, n):
    """the first paper year of a general category: the earliest of its own and those of the categories below"""
    for child in list(parent_of):
        if child not in first_pos:
            continue
        for anc in ancestors(child, parent_of):
            first_pos[anc] = np.fmin(first_pos.get(anc, np.full(n, np.nan)), first_pos[child])


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def scaler(M):
    mu = np.nanmean(M, axis=0)
    sd = np.nanstd(M, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
    return mu, sd


def scale(M, mu, sd):
    return np.nan_to_num((M - mu) / sd)


def nn_logistic(Z, y, l2=L2):
    """Logistic regression with weights >= 0 and both classes weighing the same (L-BFGS-B)."""
    from scipy.optimize import minimize
    y = np.asarray(y, dtype=float)
    n_pos, n_neg = max(1.0, y.sum()), max(1.0, len(y) - y.sum())
    sw = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)
    k = Z.shape[1]

    def f(p):
        b, w = p[0], p[1:]
        z = b + Z @ w
        loss = float((sw * (np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y))).sum()) + 0.5 * l2 * float(w @ w)
        g = sw * (expit(z) - y)
        return loss, np.concatenate([[g.sum()], Z.T @ g + l2 * w])

    x0 = np.zeros(k + 1)
    x0[0] = np.log(n_pos / n_neg)
    res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] + [(0.0, None)] * k)
    return float(res.x[0]), np.asarray(res.x[1:])


def ap_fast(y, s) -> float:
    """Average precision (no tie grouping; the scores are continuous)."""
    ys = np.asarray(y)[np.argsort(-np.asarray(s), kind="stable")]
    hits = np.flatnonzero(ys == 1)
    return float(np.mean(np.arange(1, len(hits) + 1) / (hits + 1))) if len(hits) else float("nan")


def crossfit_linear(Z, y, folds, seed):
    """Out-of-fold linear predictor of nn_logistic (for training the mix without optimism)."""
    from sklearn.model_selection import StratifiedKFold
    out = np.zeros(len(y))
    k = min(folds, int(y.sum()), int(len(y) - y.sum()))
    if k < 2:
        b, w = nn_logistic(Z, y)
        return b + Z @ w
    for a, t in StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(Z, y):
        b, w = nn_logistic(Z[a], y[a])
        out[t] = b + Z[t] @ w
    return out


# ------------------------------------------------------------------ networks ------------------------
class Network:
    def __init__(self, data_type, name, op, edges):
        self.data_type, self.name, self.op, self.edges = data_type, name, op, edges


def _sym(n, rows, cols, w):
    from scipy import sparse
    keep = (rows != cols) & np.isfinite(w) & (w > 0)
    W = sparse.csr_matrix((w[keep].astype(np.float64), (rows[keep], cols[keep])), shape=(n, n))
    return W.maximum(W.T).tocsr()


def _norm_op(W):
    from scipy import sparse
    d = np.asarray(W.sum(axis=1)).ravel()
    inv = np.zeros_like(d)
    inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
    P = (sparse.diags(inv) @ W @ sparse.diags(inv)).tocsr()
    return lambda F: P @ F


def _bipartite_op(n, gene_idx, tok_idx, n_tok):
    """Genes linked through shared tokens (domains): Dg^-1/2 B Dt^-1 B' Dg^-1/2, never built as n x n."""
    from scipy import sparse
    B = sparse.csr_matrix((np.ones(len(gene_idx)), (gene_idx, tok_idx)), shape=(n, n_tok))
    dt = np.asarray(B.sum(axis=0)).ravel()
    dt[dt == 0] = 1.0
    dg = np.asarray(B.sum(axis=1)).ravel()
    ig = np.zeros(n)
    ig[dg > 0] = 1.0 / np.sqrt(dg[dg > 0])
    Bt = B.T.tocsr()

    def op(F):
        F2 = F if F.ndim == 2 else F[:, None]
        out = ig[:, None] * (B @ ((Bt @ (ig[:, None] * F2)) / dt[:, None]))
        return out if F.ndim == 2 else out[:, 0]
    return op, int(B.nnz)


def _knn(n, M, k, seed):
    from sklearn.neighbors import NearestNeighbors
    M = np.asarray(M, dtype=np.float64)
    have = ~np.isnan(M).all(axis=1) & (np.nan_to_num(M) != 0).any(axis=1)
    idx = np.flatnonzero(have)
    if len(idx) < k + 5:
        return None
    X = np.nan_to_num(M[idx])
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    X = X[:, np.abs(X).sum(axis=0) > 0]
    if X.shape[1] == 0:
        return None
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute", n_jobs=-1).fit(X)
    dist, nb = nn.kneighbors(X)
    rows = np.repeat(idx, k + 1)
    cols = idx[nb.ravel()]
    return _sym(n, rows, cols, 1.0 - dist.ravel())


def build_networks(rp, inp, sources, log):
    have_types = {label for label, _, _ in sources}
    n = inp.n
    nets = []

    def add(data_type, name, W):
        if W is not None and W.nnz:
            nets.append(Network(data_type, name, _norm_op(W), int(W.nnz)))

    if "co-expression" in have_types and inp.coexp is not None:
        nb, r = inp.coexp
        add("co-expression", "co-expression", _sym(n, np.repeat(np.arange(n), nb.shape[1]), np.clip(nb, 0, None).ravel(),
                                                   np.where(nb.ravel() >= 0, r.ravel(), 0.0)))
    if "tissue co-expression" in have_types and inp.tissue_coexp is not None:
        for t, nb, r, _ in inp.tissue_coexp:
            add("tissue co-expression", f"co-expression in {t}",
                _sym(n, np.repeat(np.arange(n), nb.shape[1]), np.clip(nb, 0, None).ravel(),
                     np.where(nb.ravel() >= 0, r.ravel(), 0.0)))
    if "STRING links" in have_types and inp.ppi is not None:
        indptr, partner, w = inp.ppi
        add("STRING links", "STRING", _sym(n, np.repeat(np.arange(n), np.diff(indptr)), partner, np.asarray(w, float)))
    if "protein domains" in have_types and inp.family is not None:
        indptr, tok, names = inp.family
        if len(tok):
            op, nnz = _bipartite_op(n, np.repeat(np.arange(n), np.diff(indptr)), tok, len(names))
            nets.append(Network("protein domains", "shared domains", op, nnz))
    if "known TF binding sites" in have_types and inp.tfreg is not None:
        S, tf, _ = inp.tfreg
        S0 = np.nan_to_num(np.asarray(S, dtype=float))
        rows, cols = np.nonzero(S0 > 0)
        add("known TF binding sites", "TF-target links", _sym(n, rows, np.asarray(tf)[cols], np.log1p(S0[rows, cols])))
    if "chromosome region" in have_types and inp.chrom is not None:
        indptr, nbr, w = inp.chrom
        add("chromosome region", "chromosome neighbours", _sym(n, np.repeat(np.arange(n), np.diff(indptr)), nbr, np.asarray(w, float)))
    if "BLAST relatives" in have_types and inp.relatives is not None:
        indptr, rel, w = inp.relatives
        add("BLAST relatives", "BLAST relatives", _sym(n, np.repeat(np.arange(n), np.diff(indptr)), rel, np.asarray(w, float)))
    for data_type, (name, blocks) in NET_OF.items():
        bl = [b for b in blocks if b in inp.static]
        if data_type in have_types and bl:
            t0 = time.time()
            W = _knn(n, np.hstack([inp.static[b][0] for b in bl]), KNN, 0)
            add(data_type, name, W)
            log("ensemble", f"network: {name} ({time.time() - t0:.0f} s)")
    for net in nets:
        log("ensemble", f"network {net.name:28s} ({net.data_type}): {net.edges:,} links")
    return nets


TAU = 1e-4        # below this much studied-gene signal reaching a gene, its network score is "no data"


def starts(vis):
    """Two starting vectors for the propagation: the visible known examples, and every visible studied
    gene. Their ratio after spreading = the share of the studied genes reachable along the network that
    are known for the category, so studied and unstudied genes are scored on the same footing."""
    return (vis == 1).astype(float), (~np.isnan(vis)).astype(float)


def share_known(F_pos, F_known):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(F_known > TAU, F_pos / np.maximum(F_known, TAU), np.nan)


def has_data(inp, sources):
    """genes x data types: does the gene have any value of the data type (else its sub-score is neutral)."""
    H = np.zeros((inp.n, len(sources)), dtype=bool)
    for q, (_, st, gl) in enumerate(sources):
        h = np.zeros(inp.n, dtype=bool)
        for b in st:
            h |= ~np.isnan(inp.static[b][0]).all(axis=1)
        if "coexp" in gl:
            h |= (inp.coexp[0] >= 0).any(axis=1)
        if "tissue_coexp" in gl:
            for _, nb_t, _, _ in inp.tissue_coexp:
                h |= (nb_t >= 0).any(axis=1)
        if "ppi" in gl:
            h |= np.diff(inp.ppi[0]) > 0
        if "family" in gl:
            h |= np.diff(inp.family[0]) > 0
        if "tfreg" in gl:
            h |= np.nan_to_num(inp.tfreg[0]).sum(axis=1) > 0
        for name, csr in (("chrom", inp.chrom), ("relatives", inp.relatives)):
            if name in gl:
                h |= np.diff(csr[0]) > 0
        H[:, q] = h
    return H


def propagate(op, Y0):
    F = Y0.copy()
    for _ in range(ITERS):
        F = (1 - ALPHA) * Y0 + ALPHA * op(F)
    return F


# ------------------------------------------------------------------ folds ---------------------------
def gene_folds(Y, k, seed):
    """One fold per gene, shared by every category: each fold gets about 1/k of every category's known
    examples (iterative stratification, rarest category first) and about 1/k of the genes."""
    Y = np.nan_to_num(np.asarray(Y, dtype=float)) > 0
    n = Y.shape[0]
    rng = np.random.default_rng(seed)
    fold = np.full(n, -1, dtype=int)
    want_n = np.full(k, n / k)
    want_c = np.tile(Y.sum(axis=0) / k, (k, 1))
    left = np.ones(n, dtype=bool)
    while True:
        cnt = (Y & left[:, None]).sum(axis=0)
        if not cnt.any():
            break
        c = int(np.argmin(np.where(cnt > 0, cnt, np.iinfo(np.int64).max)))
        for g in rng.permutation(np.flatnonzero(left & Y[:, c])):
            best = np.flatnonzero(want_c[:, c] >= want_c[:, c].max() - 1e-9)
            if len(best) > 1:
                best = best[want_n[best] >= want_n[best].max() - 1e-9]
            f = int(rng.choice(best))
            fold[g], left[g] = f, False
            want_n[f] -= 1
            want_c[f] -= Y[g]
    for g in rng.permutation(np.flatnonzero(left)):
        f = int(rng.choice(np.flatnonzero(want_n >= want_n.max() - 1e-9)))
        fold[g] = f
        want_n[f] -= 1
    return fold


# ------------------------------------------------------------------ graph neural network ------------
GNN_BLOCK_AXES = 16  # main axes kept from each wide block of the gene's own data
GNN_DIM = 48         # axes kept from all of it together: what every gene starts from
GNN_HOPS = 2         # messages from 1 and 2 steps away along each network
GNN_HIDDEN = 16      # hidden units per input (own data; each network and step)
GNN_DROPOUT = 0.3
GNN_L2 = 1e-4
GNN_LR = 3e-3
GNN_EPOCHS = 300
GNN_PATIENCE = 30
GNN_VAL = 0.15       # share of the training genes held out for early stopping
GNN_SEEDS = 5


def _std32(H):
    mu, sd = scaler(H)
    return scale(H, mu, sd).astype(np.float32)


def gnn_inputs(inp, nets, log):
    """The GNN's inputs, all label-free: the gene's own data (every block that describes the gene
    itself, each compressed to its main axes, plus a 'no data' flag per block, then all of it together
    to GNN_DIM axes) and its average over each network's neighbours 1 to GNN_HOPS steps away (message
    passing done once, as in SIGN). Returns genes x inputs x axes (float32) and what each input is."""
    from sklearn.utils.extmath import randomized_svd
    parts = []
    for b, (M, _) in inp.static.items():
        M = np.asarray(M, dtype=np.float32)
        none = np.isnan(M).all(axis=1)
        if M.shape[1] == 0 or none.all():
            continue
        mu, sd = scaler(M)
        mu, sd = mu.astype(np.float32), sd.astype(np.float32)
        X = np.empty(M.shape, dtype=np.float32)
        for s in range(0, M.shape[0], 8192):
            X[s:s + 8192] = np.nan_to_num((M[s:s + 8192] - mu) / sd)
        if X.shape[1] > GNN_BLOCK_AXES:
            U, S, _ = randomized_svd(X, GNN_BLOCK_AXES, n_iter=4, random_state=0)
            X = (U * S).astype(np.float32)
        parts += [X, none[:, None].astype(np.float32)]
    if not parts:
        return None, []
    X0 = _std32(np.hstack(parts))
    if X0.shape[1] > GNN_DIM:
        U, S, _ = randomized_svd(X0, GNN_DIM, n_iter=4, random_state=0)
        X0 = _std32(U * S)
    what = [("own data", "the gene's own data", 0)] + [(net.name, net.data_type, h) for net in nets
                                                        for h in range(1, GNN_HOPS + 1)]
    F = np.empty((inp.n, len(what), X0.shape[1]), dtype=np.float32)
    F[:, 0] = X0
    j = 1
    for net in nets:
        H = X0.astype(np.float64)
        for _ in range(GNN_HOPS):
            H = np.asarray(net.op(H))
            F[:, j] = _std32(H)
            j += 1
    log("ensemble", f"GNN inputs: {inp.n:,} genes x {len(what)} inputs (own data + {len(nets)} networks x "
                    f"{GNN_HOPS} steps) x {X0.shape[1]} axes ({F.nbytes / 1e9:.2f} GB)")
    return F, what


class GNN:
    """SIGN-style graph neural network for all categories at once: every input (own data; each network
    and step) -> its own small layer (ReLU, dropout) -> one output per category."""

    def __init__(self, J, d, C, seed):
        self.rng = np.random.default_rng(seed)
        h = GNN_HIDDEN
        self.T = (self.rng.standard_normal((J, d, h)) * np.sqrt(2.0 / d)).astype(np.float32)
        self.b1 = np.zeros((J, h), dtype=np.float32)
        self.W = (self.rng.standard_normal((J * h, C)) * np.sqrt(1.0 / (J * h))).astype(np.float32)
        self.b2 = np.zeros(C, dtype=np.float32)

    def params(self):
        return [self.T, self.b1, self.W, self.b2]

    def forward(self, X, train=False):
        Z = np.matmul(X.transpose(1, 0, 2), self.T).transpose(1, 0, 2) + self.b1      # genes x J x h
        A = np.maximum(Z, 0.0)
        keep = None
        if train and GNN_DROPOUT > 0:
            keep = (self.rng.random(A.shape, dtype=np.float32) >= GNN_DROPOUT).astype(np.float32) / (1 - GNN_DROPOUT)
            A = A * keep
        Af = A.reshape(len(X), -1)
        return Af @ self.W + self.b2, (X, Z, keep, Af)

    def backward(self, G, cache):
        X, Z, keep, Af = cache
        gA = (G @ self.W.T).reshape(Z.shape)
        if keep is not None:
            gA = gA * keep
        gZ = gA * (Z > 0)
        return [np.matmul(X.transpose(1, 2, 0), gZ.transpose(1, 0, 2)), gZ.sum(axis=0), Af.T @ G, G.sum(axis=0)]


class _Adam:
    def __init__(self, params, lr):
        self.lr, self.t = lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads):
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= (self.lr / c1) * m / (np.sqrt(v / c2) + 1e-8)


def _gnn_weights(Y, M):
    """Per category, known examples and other studied genes weigh the same (0.5 each in total), and
    every category that has both counts the same. Hidden labels weigh nothing."""
    W = np.zeros(Y.shape, dtype=np.float32)
    for c in range(Y.shape[1]):
        pos = M[:, c] & (Y[:, c] == 1)
        neg = M[:, c] & (Y[:, c] == 0)
        if pos.any() and neg.any():
            W[pos, c] = 0.5 / pos.sum()
            W[neg, c] = 0.5 / neg.sum()
    return W / max(1, int((W.sum(axis=0) > 0).sum()))


def _gnn_loss(logits, Y, W):
    loss = float((W * (np.logaddexp(0, -logits) * Y + np.logaddexp(0, logits) * (1 - Y))).sum())
    return loss, W * (expit(logits) - Y)


def gnn_fit(F, Y, M, rows, seed):
    """One network trained on the visible labels of `rows` (Y: genes x categories; M: label visible)."""
    rng = np.random.default_rng(seed)
    rows = np.asarray(rows)
    perm = rng.permutation(len(rows))
    n_val = min(len(rows) - 1, max(1, int(round(GNN_VAL * len(rows)))))
    val, fit = rows[perm[:n_val]], rows[perm[n_val:]]
    Yf, Yv = np.nan_to_num(Y[fit]).astype(np.float32), np.nan_to_num(Y[val]).astype(np.float32)
    Wf, Wv = _gnn_weights(Yf, M[fit]), _gnn_weights(Yv, M[val])
    Xf, Xv = F[fit], F[val]
    use_val = Wv.sum() > 0
    net = GNN(F.shape[1], F.shape[2], Y.shape[1], seed)
    opt = _Adam(net.params(), GNN_LR)
    best, best_ep, wait, ep = np.inf, 0, 0, 0
    keep = [p.copy() for p in net.params()]
    for ep in range(1, GNN_EPOCHS + 1):
        logits, cache = net.forward(Xf, train=True)
        loss, G = _gnn_loss(logits, Yf, Wf)
        grads = net.backward(G, cache)
        grads[0] = grads[0] + GNN_L2 * net.T
        grads[2] = grads[2] + GNN_L2 * net.W
        opt.step(net.params(), grads)
        lv = _gnn_loss(net.forward(Xv)[0], Yv, Wv)[0] if use_val else loss
        if lv < best - 1e-6:
            best, best_ep, wait = lv, ep, 0
            keep = [p.copy() for p in net.params()]
        else:
            wait += 1
            if wait >= GNN_PATIENCE:
                break
    for p, k in zip(net.params(), keep):
        p[...] = k
    return net, {"Epochs_run": ep, "Best_epoch": best_ep,
                 "Validation_loss": round(float(best), 5) if np.isfinite(best) else np.nan}


def gnn_predict(nets_, F, rows, chunk=4096):
    """Mean probability of the networks, per gene (rows) and category."""
    rows = np.asarray(rows)
    out = np.zeros((len(rows), nets_[0].W.shape[1]), dtype=np.float32)
    for s in range(0, len(rows), chunk):
        X = F[rows[s:s + chunk]]
        out[s:s + chunk] = np.mean([expit(net.forward(X)[0]) for net in nets_], axis=0)
    return out


def gnn_scheme(F, Y, M, rows, inner_k, seeds, seed, name, train_log, tick):
    """Scores from networks that never saw the genes they score: out of fold (inner folds) for the
    training genes `rows`, and from the networks trained on all of `rows` for every gene. Each score
    is the mean over `seeds` networks."""
    n, C = Y.shape
    oof = np.full((n, C), np.nan, dtype=np.float32)
    inner = gene_folds(np.where(M[rows], np.nan_to_num(Y[rows]), 0.0), inner_k, seed + 7)
    for f in range(inner_k):
        tr, te = rows[inner != f], rows[inner == f]
        if not len(te) or not len(tr):
            continue
        nets_ = []
        for s in range(seeds):
            net, info = gnn_fit(F, Y, M, tr, seed + 101 * (f + 1) + s)
            nets_.append(net)
            train_log.append({"Scheme": name, "Part": f"inner fold {f + 1}", "Seed": s + 1, **info})
            tick()
        oof[te] = gnn_predict(nets_, F, te)
    nets_ = []
    for s in range(seeds):
        net, info = gnn_fit(F, Y, M, rows, seed + 7919 + s)
        nets_.append(net)
        train_log.append({"Scheme": name, "Part": "all training genes", "Seed": s + 1, **info})
        tick()
    return {"oof": oof, "pred": gnn_predict(nets_, F, np.arange(n))}, nets_


def gnn_importance(nets_, F, Y, M, rows, what, seed):
    """AUPRC drop per category when one input (the gene's own data, or one network at every step) is
    scrambled among the held-out genes `rows`."""
    rng = np.random.default_rng(seed)
    X = F[rows]
    y, m = np.nan_to_num(Y[rows]), M[rows]

    def aps(P):
        return np.array([ap_fast(y[m[:, c], c], P[m[:, c], c]) if (m[:, c] & (y[:, c] == 1)).any() else np.nan
                         for c in range(Y.shape[1])])

    def pred(Xp):
        return np.mean([expit(net.forward(Xp)[0]) for net in nets_], axis=0)

    base = aps(pred(X))
    groups = {}
    for j, (name, dtype, _) in enumerate(what):
        groups.setdefault((name, dtype), []).append(j)
    perm = rng.permutation(len(rows))
    out = {}
    for key, js in groups.items():
        Xp = X.copy()
        Xp[:, js] = X[perm][:, js]
        out[key] = base - aps(pred(Xp))
    return out


def run_gnn(rp, args, ens, inp, nets, modelled, Y, fold_of, first_any, first_pos, cutoff, key):
    """Train the GNN once for all categories: one scheme per outer fold, one for the time split."""
    log = rp.log
    path = ens / "cache" / "gnn.pkl"
    if path.exists():
        try:
            with open(path, "rb") as fh:
                got = pickle.load(fh)
            if got.get("key") == key:
                log("ensemble", "GNN: trained networks' scores reused from the cache")
                return got
        except Exception:
            pass
    t0 = time.time()
    F, what = gnn_inputs(inp, nets, log)
    if F is None:
        log("ensemble", "GNN: the genes have no data of their own to start from; left out")
        return None
    n, C = Y.shape
    known = ~np.isnan(Y).all(axis=1)
    M = np.repeat(known[:, None], C, axis=1)
    seeds = max(1, int(args.gnn_seeds))
    inner = max(2, args.inner_folds)
    K = int(fold_of[known].max()) + 1
    prog = rp.Progress("ensemble", (K + (1 if cutoff is not None else 0)) * (inner + 1) * seeds, "GNN networks trained")
    cnt = {"n": 0}

    def tick():
        cnt["n"] += 1
        prog.update(done=cnt["n"], note="GNN")

    schemes, train_log, imp = {}, [], []
    held = np.full((n, C), np.nan, dtype=np.float32)
    for f in range(K):
        rows = np.flatnonzero(known & (fold_of != f))
        test = np.flatnonzero(known & (fold_of == f))
        schemes[f], nets_ = gnn_scheme(F, Y, M, rows, inner, seeds, args.seed + 1000 * (f + 1),
                                       f"outer fold {f + 1}", train_log, tick)
        held[test] = schemes[f]["pred"][test]
        imp.append(gnn_importance(nets_, F, Y, M, test, what, args.seed + f))
    if cutoff is not None:
        Yt, Mt = np.full((n, C), np.nan), np.zeros((n, C), dtype=bool)
        for j, c in enumerate(modelled):
            if c in first_pos:
                y_then, train, _ = rp._time_split(Y[:, j], first_any, first_pos[c], cutoff)
                Mt[:, j] = train
                Yt[train, j] = y_then[train]
        rows = np.flatnonzero(Mt.any(axis=1))
        if len(rows) >= 20:
            schemes["time"], _ = gnn_scheme(F, Yt, Mt, rows, inner, seeds, args.seed + 99991, "time split",
                                            train_log, tick)
    del F
    rows_out = []
    for j, c in enumerate(modelled):
        drops = {k: float(np.nanmean([d[k][j] for d in imp])) if any(np.isfinite(d[k][j]) for d in imp) else np.nan
                 for k in imp[0]}
        pos = {k: max(0.0, v) for k, v in drops.items() if np.isfinite(v)}
        tot = sum(pos.values())
        for (name, dtype), v in drops.items():
            rows_out.append({"Category": c, "Input": name, "Data_type": dtype,
                             "AUPRC_drop": round(v, 5) if np.isfinite(v) else np.nan,
                             "Percent": round(100 * pos.get((name, dtype), 0.0) / tot, 1) if tot > 0 else 0.0})
    fold_ap = []
    for j, c in enumerate(modelled):
        ok = known & ~np.isnan(held[:, j])
        y = Y[ok, j]
        if 0 < y.sum() < len(y):
            fold_ap.append(ap_fast(y, held[ok, j]) / y.mean())
    log("ensemble", f"GNN done in {(time.time() - t0) / 60:.0f} min: cross-validated AUPRC / random, median over "
                    f"{len(fold_ap)} categories {np.median(fold_ap):.2f}" if fold_ap else "GNN done")
    got = {"key": key, "schemes": schemes, "col": {c: j for j, c in enumerate(modelled)},
           "importance": rows_out, "training": train_log}
    with open(path, "wb") as fh:
        pickle.dump(got, fh)
    return got


# ------------------------------------------------------------------ the models ----------------------
class Context:
    def __init__(self, rp, args, inp, sources, nets, inner, tick, gnn=None):
        self.rp, self.args, self.inp, self.sources, self.nets = rp, args, inp, sources, nets
        self.blocks = [b for _, st, _ in sources for b in st]
        self.groups = [g for _, _, gl in sources for g in gl]
        self.inner, self.tick = inner, tick
        self.has = has_data(inp, sources)
        self.gnn = gnn["schemes"] if gnn else None
        self.gcol = gnn["col"] if gnn else {}


def fit_predict(ctx, labels, train_idx, pred_idx, parts=False, scheme=None, cat=None):
    """Learn the models and the mix from the labels of train_idx (nothing else is visible) and score
    pred_idx. The GNN's scores come ready from its scheme (trained once for all categories on the same
    genes). Returns every model's scores for pred_idx, the learned weights and (parts=True) what is
    needed to explain each score."""
    from sklearn.model_selection import StratifiedKFold
    rp, args, inp, sources, nets = ctx.rp, ctx.args, ctx.inp, ctx.sources, ctx.nets
    n, K, Q = inp.n, len(sources), len(nets)
    y_tr = labels[train_idx].astype(int)
    k_in = min(ctx.inner, int(y_tr.sum()), int(len(y_tr) - y_tr.sum()))
    folds = list(StratifiedKFold(n_splits=k_in, shuffle=True, random_state=args.seed + 1).split(train_idx, y_tr))
    oof_trees = np.zeros(len(train_idx))
    oof_sub = np.zeros((len(train_idx), K))
    Yp, Yk = np.zeros((n, k_in + 1)), np.zeros((n, k_in + 1))
    for j, (a, b) in enumerate(folds):
        vis = np.full(n, np.nan)
        vis[train_idx[a]] = y_tr[a]
        Yp[:, j], Yk[:, j] = starts(vis)
        lf = rp.label_features(inp, vis)
        ia, ib = train_idx[a], train_idx[b]
        m = rp._fit_classifier(rp._design(inp, lf, ctx.blocks, ctx.groups, ia), y_tr[a], args)
        oof_trees[b] = m.predict_proba(rp._design(inp, lf, ctx.blocks, ctx.groups, ib))[:, 1]
        ctx.tick()
        for q, (_, st, gl) in enumerate(sources):
            mk = rp._fit_classifier(rp._design(inp, lf, st, gl, ia), y_tr[a], args)
            oof_sub[b, q] = mk.predict_proba(rp._design(inp, lf, st, gl, ib))[:, 1]
            ctx.tick()
    vis = np.full(n, np.nan)
    vis[train_idx] = y_tr
    Yp[:, k_in], Yk[:, k_in] = starts(vis)
    oof_net = np.zeros((len(train_idx), Q))
    net_p = np.zeros((len(pred_idx), Q))
    for q, net in enumerate(nets):
        F = share_known(propagate(net.op, Yp), propagate(net.op, Yk))
        for j, (_, b) in enumerate(folds):
            oof_net[b, q] = F[train_idx[b], j]
        net_p[:, q] = F[pred_idx, k_in]
    lf = rp.label_features(inp, vis)
    m = rp._fit_classifier(rp._design(inp, lf, ctx.blocks, ctx.groups, train_idx), y_tr, args)
    trees_p = m.predict_proba(rp._design(inp, lf, ctx.blocks, ctx.groups, pred_idx))[:, 1]
    ctx.tick()
    sub_p = np.zeros((len(pred_idx), K))
    for q, (_, st, gl) in enumerate(sources):
        mk = rp._fit_classifier(rp._design(inp, lf, st, gl, train_idx), y_tr, args)
        sub_p[:, q] = mk.predict_proba(rp._design(inp, lf, st, gl, pred_idx))[:, 1]
        ctx.tick()
    # the unified formula: weights on the standardised log-odds of the sub-scores
    L_tr = np.where(ctx.has[train_idx], logit(oof_sub), np.nan)      # no data -> neutral (z = 0)
    mu2, sd2 = scaler(L_tr)
    Z2 = scale(L_tr, mu2, sd2)
    b2, w2 = nn_logistic(Z2, y_tr)
    # the network model
    mu3, sd3 = scaler(oof_net)
    Z3 = scale(oof_net, mu3, sd3)
    b3, w3 = nn_logistic(Z3, y_tr)
    # the GNN: out-of-fold scores of the training genes and the scores of pred_idx from its scheme
    use_gnn = "gnn" in BASE and ctx.gnn is not None and scheme in ctx.gnn and cat in ctx.gcol
    if use_gnn:
        G = ctx.gnn[scheme]
        g_tr = G["oof"][train_idx, ctx.gcol[cat]].astype(float)
        g_tr = np.where(np.isnan(g_tr), np.nanmean(g_tr) if np.isfinite(g_tr).any() else 0.5, g_tr)
        g_p = G["pred"][pred_idx, ctx.gcol[cat]].astype(float)
    # the mix, learned from out-of-fold inputs
    cols = [logit(oof_trees), crossfit_linear(Z2, y_tr, ctx.inner, args.seed + 2),
            crossfit_linear(Z3, y_tr, ctx.inner, args.seed + 3)] + ([logit(g_tr)] if use_gnn else [])
    M_tr = np.column_stack(cols)
    mum, sdm = scaler(M_tr)
    Zm = scale(M_tr, mum, sdm)
    bm, wm = nn_logistic(Zm, y_tr)
    # guard: keep the mix only if, out of fold within the training genes, it ranks better than the trees
    mix_cf = crossfit_linear(Zm, y_tr, ctx.inner, args.seed + 4)
    fallback = ap_fast(y_tr, mix_cf) < ap_fast(y_tr, oof_trees)
    if fallback:
        bm, wm = 0.0, np.eye(1, M_tr.shape[1]).ravel()
    Z2p = scale(np.where(ctx.has[pred_idx], logit(sub_p), np.nan), mu2, sd2)
    Z3p = scale(net_p, mu3, sd3)
    lin2, lin3 = b2 + Z2p @ w2, b3 + Z3p @ w3
    Mp = scale(np.column_stack([logit(trees_p), lin2, lin3] + ([logit(g_p)] if use_gnn else [])), mum, sdm)
    out = {"trees": trees_p, "formula": expit(lin2), "network": expit(lin3), "ensemble": expit(bm + Mp @ wm),
           "gnn": g_p if use_gnn else np.full(len(pred_idx), np.nan),
           "w_formula": w2, "b_formula": b2, "mu_formula": mu2, "sd_formula": sd2,
           "w_network": w3, "w_mix": wm if use_gnn or "gnn" not in BASE else np.append(wm, 0.0),
           "fallback": bool(fallback)}
    if inp.family is not None or inp.relatives is not None:
        novel = np.ones(len(pred_idx), dtype=bool)
        if "family" in lf:
            novel &= ~(lf["family"][0][pred_idx, 1] > 0)
        if "relatives" in lf:
            novel &= ~(lf["relatives"][0][pred_idx, 2] > 0)
        out["novel"] = novel
    if parts:   # each term's push on the score, against the average predicted gene
        cm = wm * (Mp - Mp.mean(axis=0))
        if "gnn" in BASE and not use_gnn:
            cm = np.column_stack([cm, np.zeros(len(pred_idx))])
        out.update({"c2": w2 * (Z2p - Z2p.mean(axis=0)), "c3": w3 * (Z3p - Z3p.mean(axis=0)), "cm": cm})
    return out


# ------------------------------------------------------------------ agreement -----------------------
def model_pairs():
    return list(itertools.combinations(BASE, 2)) + [("ensemble", m) for m in BASE]


def combo_name(combo):
    return "+".join(combo)


def rule_names():
    k = len(BASE)
    return BASE + [f"any model (>=1 of {k})"] + [f"at least {j} of {k}" for j in range(2, k)] + \
        [f"all {k} models", "ensemble"]


def kappa(a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if not len(a):
        return np.nan
    po = float((a == b).mean())
    pa, pb = float(a.mean()), float(b.mean())
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def jaccard(a, b):
    u = int((a | b).sum())
    return int((a & b).sum()) / u if u else np.nan


def spearman(x, y):
    from scipy.stats import spearmanr
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.nanstd(x[ok]) == 0 or np.nanstd(y[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).correlation)


def agreement_row(cat, dec, sc):
    """How the models' own calls overlap among the unstudied genes of one category: calls of each model,
    genes called by exactly each combination of models (for an UpSet plot), Cohen's kappa, Jaccard and
    Spearman of the scores between every pair."""
    n = len(dec[BASE[0]])
    votes = np.sum([dec[m].astype(int) for m in BASE], axis=0)
    row = {"Category": cat, "Genes_scored": int(n), "Models": len(BASE),
           **{f"Calls_{m}": int(dec[m].sum()) for m in MODELS}}
    for k in range(1, len(BASE) + 1):
        for combo in itertools.combinations(BASE, k):
            sel = np.ones(n, dtype=bool)
            for m in BASE:
                sel &= dec[m] if m in combo else ~dec[m]
            row[f"Exactly_{combo_name(combo)}"] = int(sel.sum())
    for k in range(1, len(BASE) + 1):
        row[f"Called_by_{k}_models"] = int((votes == k).sum())
    for k in range(len(BASE), -1, -1):
        row[f"Ensemble_calls_with_{k}_models"] = int((dec["ensemble"] & (votes == k)).sum())
    for a, b in model_pairs():
        row[f"Kappa_{a}_{b}"] = round(kappa(dec[a], dec[b]), 4)
        row[f"Jaccard_{a}_{b}"] = round(jaccard(dec[a], dec[b]), 4)
        row[f"Spearman_{a}_{b}"] = round(spearman(sc[a], sc[b]), 4) if sc is not None else np.nan
    return row


def rule_decisions(d):
    k = len(BASE)
    votes = np.sum([d[m].astype(int) for m in BASE], axis=0)
    out = {m: d[m] for m in BASE}
    out[f"any model (>=1 of {k})"] = votes >= 1
    for j in range(2, k):
        out[f"at least {j} of {k}"] = votes >= j
    out[f"all {k} models"] = votes == k
    out["ensemble"] = d["ensemble"]
    return out


def rule_rows(cat, y, d):
    """Precision and recall of each model and each consensus rule on the known genes (cross-validation)."""
    rows = []
    known = int((y == 1).sum())
    for name, dd in rule_decisions(d).items():
        tp, called = int((dd & (y == 1)).sum()), int(dd.sum())
        prec = tp / called if called else np.nan
        rec = tp / known if known else np.nan
        f1 = 2 * prec * rec / (prec + rec) if called and tp else 0.0
        rows.append({"Category": cat, "Rule": name, "Studied_genes": int(len(y)), "Known_genes": known,
                     "Called": called, "Correct": tp, "Precision": round(prec, 4) if called else np.nan,
                     "Recall": round(rec, 4) if known else np.nan, "F1": round(f1, 4)})
    return rows


def xfit_prob(s, y, folds):
    """Calibrate fold by fold, so no known gene's own label sets its probability."""
    out = np.zeros(len(s))
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        if y[tr].sum() == 0:
            continue
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s[tr], y[tr])
        out[te] = iso.predict(s[te])
    return out


def shares(contrib, names):
    """Positive parts of each term, in % of their total."""
    pos = np.maximum(contrib, 0.0)
    tot = pos.sum()
    if tot <= 0:
        return {}, "none"
    pct = {nm: 100 * v / tot for nm, v in zip(names, pos) if v > 0}
    return pct, max(pct, key=pct.get)


def fmt_shares(pct, top=5):
    items = sorted(pct.items(), key=lambda kv: -kv[1])
    return "; ".join(f"{k} {v:.0f}%" for k, v in items[:top] if v >= 0.5)


# ------------------------------------------------------------------ main work -----------------------
def run(rp, args):
    log = rp.log
    out = Path(args.out_dir)
    ens = out / "ensemble"
    (ens / "cache").mkdir(parents=True, exist_ok=True)
    labels, cats = rp._read_out(out / "function_labels.csv"), rp._read_out(out / "function_categories.csv")
    if labels is None or cats is None:
        raise rp.MissingDependency("no function labels yet; run the pipeline's labels and function steps first")
    parent_of = {} if getattr(args, "no_hierarchy", False) else read_hierarchy(getattr(args, "categories", None))
    hier_rows = apply_hierarchy(labels, parent_of) if parent_of else []
    if hier_rows:
        n_add = sum(r["Added_from_categories_below"] for r in hier_rows)
        log("ensemble", f"label hierarchy: {n_add:,} labels added to {len(hier_rows)} general categories from the "
                        "categories under them (" + ", ".join(f"{r['Category']} +{r['Added_from_categories_below']}"
                                                         for r in hier_rows if r["Added_from_categories_below"]) + ")")
        rp.save_csv(pd.DataFrame(hier_rows), ens / "ensemble_hierarchy.csv")
    elif not getattr(args, "no_hierarchy", False):
        log("ensemble", "label hierarchy: the categories file has no 'parent' column (labels used as they are)")
    rp.require_files("ensemble", [("gene BED file (run the bed step)", args.bed)])
    genes = rp.read_bed(args.bed).drop_duplicates("Gene_ID")["Gene_ID"].tolist()
    modelled = [c for c, m in zip(cats["Category"], cats["Modelled"]) if m == "yes" and c in labels.columns]
    if args.function_categories:
        wanted = [c.strip() for c in args.function_categories.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in set(cats["Category"])]
        if unknown:
            raise rp.PipelineError(f"--function-categories: no category named {unknown}")
        modelled = [c for c in modelled if c in wanted]
    if not modelled:
        raise rp.MissingDependency("no modelled function category (see function_categories.csv)")
    inp = rp.load_function_inputs(args, genes)
    sources = inp.sources()
    if len(sources) < 2:
        raise rp.MissingDependency("fewer than two data types are available")
    names = [label for label, _, _ in sources]
    lab = labels[labels["MSU_ID"].isin(inp.index)].reset_index(drop=True)
    li = lab["MSU_ID"].map(inp.index).to_numpy(dtype=int)
    first_any = np.full(inp.n, np.nan)
    first_any[li] = pd.to_numeric(lab["First_paper_year"], errors="coerce").to_numpy()
    first_pos = {}
    years = rp._read_out(out / "function_label_years.csv")
    if years is not None:
        for c, grp in years[years["Category"] != rp.ANY_KEYWORD].groupby("Category"):
            arr = np.full(inp.n, np.nan)
            idx = grp["MSU_ID"].map(inp.index)
            ok = idx.notna().to_numpy()
            arr[idx[ok].astype(int).to_numpy()] = pd.to_numeric(grp["First_year"][ok], errors="coerce").to_numpy()
            first_pos[c] = arr
    if parent_of:
        hierarchy_years(first_pos, parent_of, inp.n)
    dated = first_any[~np.isnan(first_any)]
    tc = str(args.time_cutoff).lower()
    cutoff = (int(np.floor(np.percentile(dated, 70))) if len(dated) >= 50 else None) if tc == "auto" else \
        (None if tc in ("none", "off", "no") else int(args.time_cutoff))
    te = rp.te_loci(args.locus_info)
    is_te = np.array([g in te for g in inp.genes])
    symbols = {}
    funrice = rp._read_out(out / "funricegenes_by_gene.csv")
    if funrice is not None:
        symbols = {g: s.split(";")[0].strip() for g, s in zip(funrice["MSU_ID"], funrice["Gene_symbols"]) if s}

    # every category on the same gene list: labels (NaN = unstudied) and one shared outer fold per gene
    Y = np.full((inp.n, len(modelled)), np.nan)
    Y[li] = lab[modelled].astype(float).to_numpy()
    K = max(2, args.cv_folds)
    fold_of = np.full(inp.n, -1)
    fold_of[li] = gene_folds(Y[li], K, args.seed)
    rp.save_csv(pd.DataFrame({"MSU_ID": [inp.genes[i] for i in li], "Fold": fold_of[li] + 1}),
                ens / "ensemble_folds.csv")        # the second layer (rice_layer2.py) holds out the same genes

    log("ensemble", "building the gene-gene networks ...")
    nets = build_networks(rp, inp, sources, log)
    net_names = [net.name for net in nets]
    if not nets:
        raise rp.MissingDependency("no network could be built from the data")
    inner = max(2, args.inner_folds)
    use_gnn = not args.no_gnn
    set_models(use_gnn)
    fits_fp = (inner + 1) * (1 + len(sources))
    n_fp = K + (1 if cutoff is not None else 0)
    settings = {"version": __version__, "trees": args.fn_trees, "lr": args.fn_learning_rate, "folds": K,
                "inner": inner, "seed": args.seed, "alpha": ALPHA, "iters": ITERS, "knn": KNN, "l2": L2,
                "cutoff": cutoff, "sources": names, "nets": net_names, "n": inp.n, "models": MODELS,
                "call_precision": args.call_precision, "categories": modelled, "hierarchy": sorted(parent_of.items()),
                "gnn": [GNN_BLOCK_AXES, GNN_DIM, GNN_HOPS, GNN_HIDDEN, GNN_DROPOUT, GNN_L2, GNN_LR, GNN_EPOCHS,
                        GNN_PATIENCE, GNN_VAL, int(args.gnn_seeds)] if use_gnn else None}
    base = json.dumps(settings, sort_keys=True)
    all_labels = hashlib.sha1(json.dumps({c: [int(i) for i in np.flatnonzero(Y[:, j] == 1)]
                                          for j, c in enumerate(modelled)}, sort_keys=True).encode()
                              + fold_of.tobytes()).hexdigest()[:16]
    gnn = None
    if use_gnn:
        log("ensemble", f"GNN: one network per fold and seed for all {len(modelled)} categories at once "
                        f"({n_fp} schemes x {inner + 1} x {args.gnn_seeds} seeds)")
        gnn = run_gnn(rp, args, ens, inp, nets, modelled, Y, fold_of, first_any, first_pos, cutoff,
                      hashlib.sha1((base + all_labels).encode()).hexdigest()[:16])
        if gnn is None:
            use_gnn = False
            set_models(False)
    done, keys = {}, {}
    for c in modelled:
        y_c = lab[c].astype(float).to_numpy()
        keys[c] = hashlib.sha1(json.dumps({"settings": base, "category": c, "studied": int(len(li)),
                                           "all_labels": all_labels,
                                           "labels": [int(i) for i in li[y_c == 1]]}).encode()).hexdigest()[:16]
        f = ens / "cache" / (re.sub(r"[^A-Za-z0-9]+", "_", c) + ".pkl")
        if f.exists():
            try:
                with open(f, "rb") as fh:
                    got = pickle.load(fh)
                if got.get("key") == keys[c]:
                    done[c] = got
            except Exception:
                pass
    todo = [c for c in modelled if c not in done]
    log("ensemble", f"{len(modelled)} categories ({len(done)} already done, from the cache), {len(sources)} data types, "
                    f"{len(nets)} networks, models: {', '.join(MODELS)}; nested cross-validation {K} x {inner} folds"
                    + (f", time split at {cutoff}" if cutoff is not None else "")
                    + f": {len(todo) * n_fp * fits_fp:,} tree models to fit")
    prog = rp.Progress("ensemble", max(1, len(todo) * n_fp * fits_fp), "tree models fitted")
    counter = {"n": 0}

    def tick(note=""):
        counter["n"] += 1
        prog.update(done=counter["n"], note=note)

    ctx = Context(rp, args, inp, sources, nets, inner, tick, gnn)
    n_mix = len(BASE)
    for ci, c in enumerate(todo):
        t0 = time.time()
        y = Y[:, modelled.index(c)].copy()
        known_idx = np.flatnonzero(~np.isnan(y))
        n_pos = int(np.nansum(y))
        if n_pos < 2 or len(known_idx) - n_pos < 2:
            log("ensemble", f"{c}: too few genes on one side to test; skipped")
            continue
        ctx.tick = lambda c=c, ci=ci: tick(f"category {ci + 1}/{len(todo)}: {c}")
        unknown_idx = np.flatnonzero(np.isnan(y))
        oof = {m: np.full(inp.n, np.nan) for m in MODELS}
        unk = {m: np.zeros(len(unknown_idx)) for m in MODELS}
        C2, C3, CM = np.zeros((inp.n, len(sources))), np.zeros((inp.n, len(nets))), np.zeros((inp.n, n_mix))
        fold_w = {"w_formula": [], "b_formula": [], "mu_formula": [], "sd_formula": [], "w_network": [], "w_mix": []}
        fallbacks, folds = 0, 0
        novel = np.zeros(inp.n, dtype=bool)
        fold_ids = [f for f in range(K) if (fold_of[known_idx] == f).any()]
        for f_no in fold_ids:
            t_idx = known_idx[fold_of[known_idx] == f_no]
            tr_idx = known_idx[fold_of[known_idx] != f_no]
            r = fit_predict(ctx, y, tr_idx, np.concatenate([t_idx, unknown_idx]), parts=True, scheme=f_no, cat=c)
            folds += 1
            nt = len(t_idx)
            for m in MODELS:
                oof[m][t_idx] = r[m][:nt]
                unk[m] += r[m][nt:] / len(fold_ids)
            C2[t_idx], C3[t_idx], CM[t_idx] = r["c2"][:nt], r["c3"][:nt], r["cm"][:nt]
            C2[unknown_idx] += r["c2"][nt:] / len(fold_ids)
            C3[unknown_idx] += r["c3"][nt:] / len(fold_ids)
            CM[unknown_idx] += r["cm"][nt:] / len(fold_ids)
            for k in fold_w:
                fold_w[k].append(r[k])
            fallbacks += r["fallback"]
            if "novel" in r:
                novel[t_idx] = r["novel"][:nt]
        val_rows = []
        test_name = f"{K}-fold cross-validation"
        yk = y[known_idx]
        for m in MODELS:
            met = rp._rank_metrics(yk, oof[m][known_idx])
            if met:
                val_rows.append({"Category": c, "Test": test_name, "Model": m, **met})
        if novel.any():
            sel = known_idx[novel[known_idx]]
            for m in MODELS:
                met = rp._rank_metrics(y[sel], oof[m][sel])
                if met and met["Known_genes_tested"] >= 5:
                    val_rows.append({"Category": c, "Test": "cross-validation, genes without a known relative",
                                     "Model": m, **met})
        if cutoff is not None and c in first_pos:
            y_then, train, test = rp._time_split(y, first_any, first_pos[c], cutoff)
            if (y_then[train] == 1).sum() >= 10 and (y[test] == 1).sum() >= 5 and (y[test] == 0).sum() >= 5:
                tr_i, te_i = np.flatnonzero(train), np.flatnonzero(test)
                r = fit_predict(ctx, y_then, tr_i, te_i, scheme="time", cat=c)
                for m in MODELS:
                    if np.isnan(r[m]).any():
                        continue
                    met = rp._rank_metrics(y[te_i], r[m])
                    if met:
                        val_rows.append({"Category": c, "Test": f"papers up to {cutoff} -> genes first published "
                                                               f"after {cutoff}", "Model": m, **met})
        # studied genes: their cross-validated score; unstudied genes: the mean of the fold models, so both
        # are on the scale of the precision curve
        final = {m: oof[m].copy() for m in MODELS}
        for m in MODELS:
            final[m][unknown_idx] = unk[m]
        r = {k: np.mean(np.vstack(v), axis=0) for k, v in fold_w.items() if k != "b_formula"}
        r["b_formula"] = float(np.mean(fold_w["b_formula"]))
        sd_w = {k: np.std(np.vstack(fold_w[k]), axis=0) for k in ("w_formula", "w_network", "w_mix")}
        curves = {m: rp._precision_curve(yk, oof[m][known_idx]) for m in MODELS}
        prec = {m: rp._est_precision(final[m], curves[m]) for m in MODELS}      # as in the pipeline (cumulative)
        prob = {}                                                                   # local: used for the calls
        for m in MODELS:
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(oof[m][known_idx], yk)
            prob[m] = iso.predict(final[m])
        weights = [{"Category": c, "Layer": "formula", "Term": k, "Data_type": k, "Weight": float(w),
                    "Weight_SD_over_folds": float(sd)} for k, w, sd in zip(names, r["w_formula"], sd_w["w_formula"])]
        weights += [{"Category": c, "Layer": "network", "Term": net.name, "Data_type": net.data_type, "Weight": float(w),
                     "Weight_SD_over_folds": float(sd)} for net, w, sd in zip(nets, r["w_network"], sd_w["w_network"])]
        weights += [{"Category": c, "Layer": "mix", "Term": m, "Data_type": "", "Weight": float(w),
                     "Weight_SD_over_folds": float(sd)} for m, w, sd in zip(BASE, r["w_mix"], sd_w["w_mix"])]
        formula = [{"Category": c, "Term": "(intercept)", "Weight": r["b_formula"], "Sub_score_mean": np.nan,
                    "Sub_score_sd": np.nan}]
        formula += [{"Category": c, "Term": k, "Weight": float(w), "Sub_score_mean": float(mu), "Sub_score_sd": float(sd)}
                    for k, w, mu, sd in zip(names, r["w_formula"], r["mu_formula"], r["sd_formula"])]
        # calls with their explanation
        cp = args.call_precision
        calls = []
        for g in np.flatnonzero((prob["ensemble"] >= cp) & (y != 1) & ~is_te):
            p2, main = shares(C2[g], names)
            by_type = {}
            for net, v in zip(nets, C3[g]):
                by_type[net.data_type] = by_type.get(net.data_type, 0.0) + v
            p3, _ = shares(np.array(list(by_type.values())), list(by_type))
            pm, _ = shares(CM[g], [LABEL[m] for m in BASE])
            agree = sum(prob[m][g] >= cp for m in BASE)
            row = {"MSU_ID": inp.genes[g], "Symbol": symbols.get(inp.genes[g], ""), "Category": c,
                   "Kind": "prediction" if np.isnan(y[g]) else "additional (gene already studied for something else)",
                   "Score": round(float(final["ensemble"][g]), 4),
                   "Probability": round(float(prob["ensemble"][g]), 3),
                   "Precision_in_testing": round(float(prec["ensemble"][g]), 3),
                   "Reliability": "High" if prob["ensemble"][g] >= 0.7 else "Medium",
                   "Models_agreeing": f"{agree}/{len(BASE)}"}
            row.update({f"{LABEL[m]}_probability": round(float(prob[m][g]), 3) for m in BASE})
            row.update({"Main_data_type": main, "Formula_breakdown": fmt_shares(p2),
                        "Network_breakdown": fmt_shares(p3), "Model_shares": fmt_shares(pm, len(BASE))})
            calls.append(row)
        # every model on its own: calls, agreement among the unstudied genes, consensus rules on the known genes
        unst = np.flatnonzero(np.isnan(y) & ~is_te)
        calls_by_model = []
        for m in MODELS:
            for g in np.flatnonzero((prob[m] >= cp) & (y != 1) & ~is_te):
                calls_by_model.append({"MSU_ID": inp.genes[g], "Symbol": symbols.get(inp.genes[g], ""), "Category": c,
                                       "Model": m, "Kind": "prediction" if np.isnan(y[g]) else
                                       "additional (gene already studied for something else)",
                                       "Probability": round(float(prob[m][g]), 3), "Score": round(float(final[m][g]), 4)})
        dec = {m: prob[m][unst] >= cp for m in MODELS}
        agreement = agreement_row(c, dec, {m: final[m][unst] for m in MODELS})
        pk = {m: xfit_prob(oof[m][known_idx], yk.astype(int), fold_of[known_idx]) for m in MODELS}
        rules = rule_rows(c, yk.astype(int), {m: pk[m] >= cp for m in MODELS})
        result = {"key": keys[c], "validation": val_rows, "weights": weights, "formula": formula,
                  "calls": calls, "score": final["ensemble"].astype(np.float32),
                  "probability": prob["ensemble"].astype(np.float32), "known": int(n_pos),
                  "mix_used": f"{folds - fallbacks}/{folds} folds",
                  "calls_by_model": calls_by_model, "agreement": agreement, "rules": rules,
                  "dec": {m: dec[m] for m in MODELS},
                  "prob_models": {m: prob[m].astype(np.float32) for m in MODELS}}
        with open(ens / "cache" / (re.sub(r"[^A-Za-z0-9]+", "_", c) + ".pkl"), "wb") as fh:
            pickle.dump(result, fh)
        done[c] = result
        v = pd.DataFrame(val_rows)
        cvv = v[v["Test"] == test_name].set_index("Model")["AUPRC_vs_random"] if len(v) else pd.Series(dtype=float)
        log("ensemble", f"{c:28s} AUPRC/random  " + "  ".join(f"{m} {cvv.get(m, np.nan):5.2f}" for m in MODELS)
                        + f"   {len([x for x in calls if x['Kind'] == 'prediction'])} new genes called"
                        f"   mix used in {folds - fallbacks}/{folds} folds"
                        f"   ({(time.time() - t0) / 60:.0f} min)")
    write_outputs(rp, args, ens, inp, modelled, done, names, symbols, is_te, gnn)


def write_outputs(rp, args, ens, inp, modelled, done, names, symbols, is_te, gnn=None):
    log = rp.log
    cats = [c for c in modelled if c in done]
    if not cats:
        raise rp.MissingDependency("no category could be tested")
    val = pd.DataFrame([row for c in cats for row in done[c]["validation"]])
    rp.save_csv(val, ens / "ensemble_validation.csv")
    w = pd.DataFrame([row for c in cats for row in done[c]["weights"]])
    w["Percent"] = w.groupby(["Category", "Layer"])["Weight"].transform(lambda s: 100 * s / s.sum() if s.sum() > 0 else 0.0).round(1)
    rp.save_csv(w, ens / "ensemble_weights.csv")
    fm = pd.DataFrame([row for c in cats for row in done[c]["formula"]])
    tot = fm[fm["Term"] != "(intercept)"].groupby("Category")["Weight"].sum()
    fm["Percent"] = [round(100 * wt / tot[c], 1) if t != "(intercept)" and tot.get(c, 0) > 0 else np.nan
                     for c, t, wt in zip(fm["Category"], fm["Term"], fm["Weight"])]
    rp.save_csv(fm, ens / "ensemble_formula.csv")
    calls = pd.DataFrame([row for c in cats for row in done[c]["calls"]])
    if len(calls):
        calls = calls.sort_values(["Category", "Probability", "Score"], ascending=[True, False, False])
    rp.save_csv(calls, ens / "ensemble_calls.csv")
    pred = pd.DataFrame({"MSU_ID": inp.genes, "Symbol": [symbols.get(g, "") for g in inp.genes],
                         "TE_related": np.where(is_te, "yes", "no")})
    for c in cats:
        pred[c] = np.round(done[c]["score"], 6)        # 6 decimals: the second layer reads these scores
    found = {}
    if len(calls):
        for g, c, p in zip(calls["MSU_ID"], calls["Category"], calls["Probability"]):
            found.setdefault(g, []).append((p, c))
    pred["Predicted_functions"] = ["; ".join(f"{c} ({p:.2f})" for p, c in sorted(found.get(g, []), reverse=True)[:3])
                                   for g in inp.genes]
    pred["All_calls"] = ["; ".join(f"{c} ({p:.2f})" for p, c in sorted(found.get(g, []), reverse=True)) for g in inp.genes]
    rp.save_csv(pred, ens / "ensemble_predictions.csv")
    # summary: the models side by side
    pipe_calls = {}
    ev = rp._read_out(Path(args.out_dir) / "function_evidence.csv")
    if ev is not None and "Kind" in ev.columns:
        pipe_calls = ev[ev["Kind"] == "prediction"].groupby("Category").size().to_dict()
    cv = val[val["Test"].str.endswith("fold cross-validation")]
    nb = len(BASE)
    rows = []
    for c in cats:
        g = cv[cv["Category"] == c].set_index("Model")
        row = {"Category": c, "Known_genes": done[c]["known"]}
        for m in MODELS:
            row[f"AUROC_{m}"] = float(g.loc[m, "AUROC"]) if m in g.index else np.nan
            row[f"AUPRC_vs_random_{m}"] = float(g.loc[m, "AUPRC_vs_random"]) if m in g.index else np.nan
        fr = {m: row[f"AUPRC_vs_random_{m}"] for m in MODELS}
        row["Best_model"] = max(fr, key=lambda m: -np.inf if np.isnan(fr[m]) else fr[m])
        row["Ensemble_minus_trees_AUPRC"] = round(float(g.loc["ensemble", "AUPRC"] - g.loc["trees", "AUPRC"]), 4) \
            if {"ensemble", "trees"} <= set(g.index) else np.nan
        cc = calls[(calls["Category"] == c) & (calls["Kind"] == "prediction")] if len(calls) else calls
        row["New_genes_called"] = int(len(cc))
        row["New_genes_called_probability_0.7"] = int((cc["Probability"] >= 0.7).sum()) if len(cc) else 0
        row[f"New_genes_called_by_all_{nb}_models"] = int((cc["Models_agreeing"] == f"{nb}/{nb}").sum()) if len(cc) else 0
        row["Pipeline_new_genes_called"] = int(pipe_calls.get(c, 0))
        f = fm[(fm["Category"] == c) & (fm["Term"] != "(intercept)")].sort_values("Percent", ascending=False)
        row["Formula_top_data_types"] = "; ".join(f"{t} {p:.0f}%" for t, p in zip(f["Term"], f["Percent"]) if p >= 1)
        wm = w[(w["Category"] == c) & (w["Layer"] == "mix")]
        row["Mix_weights"] = "; ".join(f"{t} {p:.0f}%" for t, p in zip(wm["Term"], wm["Percent"]))
        row["Mix_used"] = done[c].get("mix_used", "")
        rows.append(row)
    summ = pd.DataFrame(rows)
    rp.save_csv(summ, ens / "ensemble_summary.csv")
    better = int((summ["Ensemble_minus_trees_AUPRC"] > 0).sum())
    log("ensemble", f"ensemble beats the trees (cross-validated AUPRC) in {better} of {len(summ)} categories; "
                    f"median gain {np.nanmedian(summ['Ensemble_minus_trees_AUPRC']):+.3f}")
    for m in BASE:
        col = f"AUPRC_vs_random_{m}"
        log("ensemble", f"median AUPRC / random over categories, {m:8s} {np.nanmedian(summ[col]):.2f}")
    log("ensemble", f"{int((calls['Kind'] == 'prediction').sum()) if len(calls) else 0:,} new gene-category calls "
                    f"(pipeline: {sum(pipe_calls.values()):,}) -> {ens}/")
    for c in cats[:40]:
        f = fm[(fm["Category"] == c) & (fm["Term"] != "(intercept)") & (fm["Percent"] >= 5)].sort_values("Percent", ascending=False)
        b = fm[(fm["Category"] == c) & (fm["Term"] == "(intercept)")]["Weight"].iloc[0]
        terms = " + ".join(f"{wt:.2f}*z[{t}]" for t, wt in zip(f["Term"], f["Weight"]))
        log("ensemble", f"formula {c}: score = sigmoid({b:.2f} + {terms}{' + ...' if len(f) < len(names) else ''})")
    if gnn:
        imp = pd.DataFrame([r for r in gnn["importance"] if r["Category"] in cats])
        if len(imp):
            allc = imp.groupby(["Input", "Data_type"], sort=False)["AUPRC_drop"].mean().reset_index()
            pos = allc["AUPRC_drop"].clip(lower=0)
            allc["Percent"] = (100 * pos / pos.sum()).round(1) if pos.sum() > 0 else 0.0
            allc.insert(0, "Category", "all categories")
            imp = pd.concat([imp, allc], ignore_index=True)
            imp["AUPRC_drop"] = imp["AUPRC_drop"].round(5)
        rp.save_csv(imp, ens / "ensemble_gnn_importance.csv")
        rp.save_csv(pd.DataFrame(gnn["training"]), ens / "ensemble_gnn_training.csv")
        if len(imp):
            top = imp[imp["Category"] == "all categories"].sort_values("AUPRC_drop", ascending=False).head(5)
            log("ensemble", "GNN relies most on (AUPRC drop when scrambled, mean over categories): "
                            + ", ".join(f"{i} {d:+.3f}" for i, d in zip(top["Input"], top["AUPRC_drop"])))
    write_model_outputs(rp, ens, inp, cats, done, symbols, is_te)
    log("ensemble", "draw the figures with:  Rscript rice_figures.R")


def write_model_outputs(rp, ens, inp, cats, done, symbols, is_te):
    """Each model's own predictions, how much the models agree, and consensus rules on the known genes."""
    log = rp.log
    bym = pd.DataFrame([r for c in cats for r in done[c]["calls_by_model"]])
    if len(bym):
        bym = bym.sort_values(["Category", "Model", "Probability"], ascending=[True, True, False])
    rp.save_csv(bym, ens / "ensemble_calls_by_model.csv")
    for m in MODELS:
        dfm = pd.DataFrame({"MSU_ID": inp.genes, "Symbol": [symbols.get(g, "") for g in inp.genes],
                            "TE_related": np.where(is_te, "yes", "no")})
        for c in cats:
            dfm[c] = np.round(done[c]["prob_models"][m], 3)
        rp.save_csv(dfm, ens / f"ensemble_probability_{m}.csv")
    ag = pd.DataFrame([done[c]["agreement"] for c in cats])
    dec_all = {m: np.concatenate([done[c]["dec"][m] for c in cats]) for m in MODELS}
    pooled = agreement_row("all categories", dec_all, None)
    for a, b in model_pairs():
        pooled[f"Spearman_{a}_{b}"] = round(float(np.nanmedian(ag[f"Spearman_{a}_{b}"])), 4) if len(ag) else np.nan
    ag = pd.concat([ag, pd.DataFrame([pooled])], ignore_index=True)
    rp.save_csv(ag, ens / "ensemble_agreement.csv")
    ru = pd.DataFrame([r for c in cats for r in done[c]["rules"]])
    tot = []
    for rule in rule_names():
        g = ru[ru["Rule"] == rule]
        called, correct, known = int(g["Called"].sum()), int(g["Correct"].sum()), int(g["Known_genes"].sum())
        prec = correct / called if called else np.nan
        rec = correct / known if known else np.nan
        tot.append({"Category": "all categories", "Rule": rule, "Studied_genes": int(g["Studied_genes"].sum()),
                    "Known_genes": known, "Called": called, "Correct": correct,
                    "Precision": round(prec, 4) if called else np.nan, "Recall": round(rec, 4) if known else np.nan,
                    "F1": round(2 * prec * rec / (prec + rec), 4) if called and correct else 0.0})
    ru = pd.concat([ru, pd.DataFrame(tot)], ignore_index=True)
    rp.save_csv(ru, ens / "ensemble_rules_on_known_genes.csv")
    nb = len(BASE)
    log("ensemble", "each model on its own (unstudied genes, probability >= the call threshold): "
                    + ", ".join(f"{m} {pooled[f'Calls_{m}']:,}" for m in MODELS)
                    + f"; called by all {nb} {pooled[f'Exactly_{combo_name(BASE)}']:,}")
    log("ensemble", "agreement (Cohen's kappa, all categories): "
                    + ", ".join(f"{a}-{b} {pooled[f'Kappa_{a}_{b}']:.2f}" for a, b in itertools.combinations(BASE, 2)))
    for r in tot:
        log("ensemble", f"on the known genes (cross-validation)  {r['Rule']:22s} precision {r['Precision']:.2f}"
                        f"  recall {r['Recall']:.2f}  ({r['Called']:,} called)")
    log("ensemble", f"-> ensemble_calls_by_model.csv, ensemble_probability_<model>.csv, ensemble_agreement.csv, "
                    f"ensemble_rules_on_known_genes.csv in {ens}/")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--pipeline", default=str(Path(__file__).resolve().parent / "rice_pipeline.py"))
    own.add_argument("--inner-folds", type=int, default=5)
    own.add_argument("--no-gnn", action="store_true")
    own.add_argument("--gnn-seeds", type=int, default=GNN_SEEDS)
    own.add_argument("--no-hierarchy", action="store_true")
    own.add_argument("-h", "--help", action="store_true")
    mine, rest = own.parse_known_args(argv)
    if mine.help:
        print(__doc__)
        print("options of this script:\n  --inner-folds N   inner cross-validation folds (default 5)\n"
              "  --no-gnn          leave the graph neural network out (three models and their mix)\n"
              f"  --gnn-seeds N     GNN networks averaged per fold (default {GNN_SEEDS})\n"
              "  --no-hierarchy    use the labels as they are (no labels added to general categories from the "
              "categories under them)\n"
              "  --pipeline PATH   rice_pipeline.py to use (default: next to this script)\n"
              "and any option of rice_pipeline.py: --function-categories, --fn-trees, --cv-folds, --seed, "
              "--call-precision, --time-cutoff, --out-dir ...")
        return 0
    pipe = Path(mine.pipeline)
    if not pipe.exists() and Path("rice_pipeline.py").exists():
        pipe = Path("rice_pipeline.py")
    rp = load_pipeline(pipe)
    parser = rp.build_parser()
    args = parser.parse_args(["function"] + rest)
    rp.resolve_paths(args, parser)
    args.inner_folds, args.no_gnn, args.gnn_seeds = mine.inner_folds, mine.no_gnn, mine.gnn_seeds
    args.no_hierarchy = mine.no_hierarchy
    rp.MONITOR.out_dir = None          # leave the pipeline's run status alone
    print(f"rice_ensemble {__version__} with rice_pipeline {getattr(rp, '__version__', '?')}", flush=True)
    try:
        run(rp, args)
    except (rp.MissingDependency, rp.PipelineError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again: finished categories are kept in output/ensemble/cache/.",
              file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
