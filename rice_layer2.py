#!/usr/bin/env python3
"""
rice_layer2.py - the second layer: your rules on top of the first layer (rice_ensemble.py).

A rule says: IF a known gene is in category A (and B), THEN it is often in the target category too. The rules
you ticked in the sheet 'Combo rules for the second layer' are in data/layer2_rules.tsv (one per line; edit it
freely). For every target with rules, the second layer learns how much each rule helps:

    score2 = sigmoid(b + w0*z[own first-layer score] + w1*z[score for A] + w2*z[score for B]
                       + w3*z[A and B both high] + ...)

  z            a first-layer score on the log-odds scale, standardised (mean 0, SD 1 over the training genes)
  both high    the lower of the two z values of a pair rule: high only if the gene scores high for A AND for B
  weights >= 0 a rule can only raise a score, never lower it (a rule says 'often ALSO in the target')

It uses only the first layer's cross-validated scores (output/ensemble/ensemble_predictions.csv): a studied
gene's score for EVERY category came from models that never saw any of its labels (one fold per gene, shared
by all categories), so the rule inputs carry no answer. Keywords and papers stay answers, never inputs.

HOW IT IS TESTED
  The first layer's own 5 folds (output/ensemble/ensemble_folds.csv). In each fold the second layer is fitted
  on the other 4 folds and scores the held-out genes; their AUPRC is compared with the first layer's on the
  very same genes. A paired bootstrap (the studied genes resampled --boot times, default 1000) says how often
  the second layer wins. A target KEEPS its second layer only if the AUPRC rises by at least --min-gain
  (default 0.005) AND the second layer wins in at least --min-support of the resamples (default 0.95).
  Otherwise the target keeps its first-layer score and calls. (A target is kept because it gained, so the
  gain of the kept targets is a little optimistic; the bootstrap rule keeps that small.)
  Unstudied genes get the mean score of the 5 fold models, as in the first layer. Calls as in the first
  layer: probability (isotonic calibration on the cross-validated scores) >= --call-precision (default 0.5;
  High >= 0.7); genes already known for the category and transposon-related genes are never called.

OUTPUTS (output/layer2/)
  layer2_summary.csv       per target with rules: the rules used, AUPRC of the first and the second layer,
                           the gain and its 95% interval, bootstrap support, folds better, KEPT or not and why,
                           the weight of each input, calls before and after
  layer2_validation.csv    per target and layer: AUROC, AUPRC, AUPRC / random, precision in the top 10
  layer2_weights.csv       the learned weights: mean and SD over the 5 folds, % of their sum
  layer2_rules_used.csv    every line of the rules file: used, or why not; the weight of its input
  layer2_calls.csv         the calls if the second layer decided: the second layer's where it was kept, the
                           first layer's elsewhere (column Layer); second-layer calls carry their rule breakdown
  layer2_predictions.csv   the second layer's scores per gene and category (the columns of ensemble_predictions.csv)
  SINCE 2026-11-25 the second layer no longer decides: rice_final.py makes the final predictions from the first
  layer and uses these scores only to break near-ties (output/final/). layer2_changes.csv shows what the second
  layer WOULD have changed.
  layer2_changes.csv       the calls the second layer added or dropped, with both probabilities

    cd ~/rice_pipeline
    python rice_layer2.py --check        # quick: are the rule names in the categories file?
    python rice_layer2.py                # after rice_ensemble.py; a few minutes
    (own options: --rules PATH, --min-gain X, --min-support X, --boot N, --no-hierarchy; and any option of
     rice_pipeline.py: --out-dir, --categories, --call-precision, --seed ...)
Draw the figures with:  Rscript rice_figures.R   (FigL1, FigL2; FigD1-D8 then use the final calls)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rice_ensemble as RE  # noqa: E402  (same folder: hierarchy, logistic layer, folds)

__version__ = "2026-11-20"
NOT_CAT = {"MSU_ID", "Symbol", "TE_related", "Predicted_functions", "All_calls"}
BASE_MODELS = ["trees", "formula", "network", "gnn"]
MODEL_LABEL = {"trees": "Trees", "formula": "Formula", "network": "Network", "gnn": "GNN"}
MIN_KNOWN = 10      # a target needs this many known genes (and as many studied genes that are not) to be tested
OWN = "own score"


# ------------------------------------------------------------------ reading -------------------------
def read_groups(path) -> dict:
    """category -> group from the categories file's 'group' column ({} for a file without one)"""
    out, head = {}, None
    p = Path(path) if path else None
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
            return out
        if "group" in head:
            i = head.index("group")
            out[parts[0]] = parts[i] if len(parts) > i else ""
    return out


def related(a, t, parent_of) -> bool:
    """a is above or below t in the catalog (then a gene known for one is known for the other)"""
    return a in RE.ancestors(t, parent_of) or t in RE.ancestors(a, parent_of)


def read_rules(path, scored, catalog, parent_of):
    """The rules file -> ({target: {"inputs": [...], "pairs": [(a, b)], "rules": [...]}}, rows for
    layer2_rules_used.csv). scored: categories with a first-layer score; catalog: every category name."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    rows = []
    for ln in p.read_text(encoding="utf-8-sig").splitlines():
        if ln.strip() and not ln.lstrip().startswith("#"):
            rows.append([x.strip() for x in ln.split("\t")])
    head = ["target", "if_a", "and_b"]
    if rows and [x.lower() for x in rows[0][:2]] == ["target", "if_a"]:
        head = [x.lower() for x in rows[0]]
        rows = rows[1:]
    col = {h: i for i, h in enumerate(head)}

    def get(r, k):
        i = col.get(k)
        return r[i].strip() if i is not None and i < len(r) else ""

    exact = {c.lower(): c for c in catalog}
    in_catalog, in_scored = set(catalog), set(scored)
    by_target, used_rows, seen = {}, [], set()
    for r in rows:
        t, a, b = (exact.get(get(r, k).lower(), get(r, k)) for k in ("target", "if_a", "and_b"))
        kind = "pair" if b else "single"
        names = [x for x in (t, a, b) if x]
        if not t or not a:
            status = "not used: a rule needs a target and if_a"
        elif [x for x in names if x not in in_catalog]:
            status = "not used: not in the categories file: " + ", ".join(x for x in names if x not in in_catalog)
        elif [x for x in names if x not in in_scored]:
            status = ("not used: no first-layer score (too few known genes to model): "
                      + ", ".join(x for x in names if x not in in_scored))
        elif a == t or b == t or (b and a == b):
            status = "not used: the same category twice"
        elif related(a, t, parent_of) or (b and related(b, t, parent_of)):
            status = "not used: a category above or below the target (its known genes are the target's)"
        else:
            key = (t, a) if not b else (t,) + tuple(sorted((a, b)))
            if key in seen:
                status = "not used: listed twice"
            else:
                seen.add(key)
                d = by_target.setdefault(t, {"inputs": [], "pairs": [], "rules": []})
                for x in (a, b):
                    if x and x not in d["inputs"]:
                        d["inputs"].append(x)
                if b:
                    d["pairs"].append((a, b))
                d["rules"].append(f"IF {a} AND {b}" if b else f"IF {a}")
                status = "used"
        used_rows.append({"Target": t, "If_A": a, "And_B": b, "Kind": kind, "Status": status})
    return by_target, used_rows


# ------------------------------------------------------------------ the model -----------------------
def design(L, pair_idx, tr):
    """L: genes x terms (own score, then the input categories), log-odds. Standardised on the training genes
    tr; each pair adds 'both high' = the lower z of its two categories, itself standardised."""
    mu, sd = RE.scaler(L[tr])
    Z = RE.scale(L, mu, sd)
    if pair_idx:
        A = np.column_stack([np.minimum(Z[:, a], Z[:, b]) for a, b in pair_idx])
        mu2, sd2 = RE.scaler(A[tr])
        Z = np.column_stack([Z, RE.scale(A, mu2, sd2)])
    return Z


def ap(y, s) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(np.asarray(y).astype(int), np.asarray(s, dtype=float)))


def boot_gain(y, s1, s2, rounds, rng):
    """Paired bootstrap of the AUPRC gain: (share of resamples where the second layer wins, 2.5%, 97.5%)"""
    n = len(y)
    if rounds < 10:
        return np.nan, np.nan, np.nan
    g = []
    for _ in range(rounds):
        i = rng.integers(0, n, n)
        yb = y[i]
        k = int(yb.sum())
        if k == 0 or k == n:
            continue
        g.append(RE.ap_fast(yb, s2[i]) - RE.ap_fast(yb, s1[i]))
    if not g:
        return np.nan, np.nan, np.nan
    g = np.asarray(g)
    return float((g > 0).mean()), float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def model_p(table, gene, cat) -> float:
    """one model's probability for a gene and category from ensemble_probability_<model>.csv (NaN if absent)"""
    try:
        return float(table.at[gene, cat])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def isotonic(scores, labels):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, labels)


# ------------------------------------------------------------------ main work -----------------------
def check(rp, args):
    """--check: the rule names against the categories file (before any run)"""
    catalog = [c[0] for c in rp.load_categories(args.categories)]
    parent_of = {} if args.no_hierarchy else RE.read_hierarchy(args.categories)
    try:
        by_target, rows = read_rules(args.rules, catalog, catalog, parent_of)
    except FileNotFoundError:
        print(f"ERROR: no rules file {args.rules} (copy layer2_rules.tsv into data/, or give --rules PATH)")
        return 1
    bad = [r for r in rows if r["Status"] != "used"]
    n_pair = sum(r["Kind"] == "pair" for r in rows if r["Status"] == "used")
    n_single = sum(r["Kind"] == "single" for r in rows if r["Status"] == "used")
    print(f"{args.rules}: {len(rows)} rules; usable {n_pair} pair + {n_single} single for {len(by_target)} targets "
          f"(categories: {args.categories}, {len(catalog)})")
    for r in bad:
        print(f"  {r['Target']} <- {r['If_A']}{' AND ' + r['And_B'] if r['And_B'] else ''}: {r['Status']}")
    print("Whether each category gets a first-layer score (25+ known genes) shows only after rice_ensemble.py.")
    return 0 if not bad else 2


def run(rp, args):
    log = rp.log
    t_start = time.time()
    out = Path(args.out_dir)
    ens, l2 = out / "ensemble", out / "layer2"
    pred = rp._read_out(ens / "ensemble_predictions.csv")
    if pred is None:
        raise rp.MissingDependency("no first layer yet (output/ensemble/ensemble_predictions.csv): run rice_ensemble.py first")
    labels = rp._read_out(out / "function_labels.csv")
    if labels is None:
        raise rp.MissingDependency("no function labels (output/function_labels.csv): run the pipeline first")
    cats = [c for c in pred.columns if c not in NOT_CAT]
    if not cats:
        raise rp.PipelineError("ensemble_predictions.csv has no category columns")
    parent_of = {} if args.no_hierarchy else RE.read_hierarchy(args.categories)
    if parent_of:
        RE.apply_hierarchy(labels, parent_of)      # as the first layer: a gene known for a category is known above it
    try:
        catalog = [c[0] for c in rp.load_categories(args.categories)]
    except Exception:
        catalog = list(cats)
    catalog = list(dict.fromkeys(catalog + cats))
    groups = read_groups(args.categories)
    try:
        by_target, rule_rows = read_rules(args.rules, cats, catalog, parent_of)
    except FileNotFoundError:
        raise rp.MissingDependency(f"no rules file {args.rules}: copy layer2_rules.tsv into data/ (or give --rules PATH)")
    n_used = sum(r["Status"] == "used" for r in rule_rows)
    log("layer2", f"rules: {len(rule_rows)} in {args.rules}; {n_used} usable for {len(by_target)} targets"
                  + (f"; {len(rule_rows) - n_used} not usable (see layer2_rules_used.csv)" if n_used < len(rule_rows) else ""))
    for r in rule_rows:
        if r["Status"] != "used":
            log("layer2", f"  not used: {r['Target']} <- {r['If_A']}{' AND ' + r['And_B'] if r['And_B'] else ''} "
                          f"({r['Status'][10:]})")
    if not by_target:
        raise rp.PipelineError("no usable rule: check the names in the rules file (python rice_layer2.py --check)")

    genes = pred["MSU_ID"].tolist()
    gidx = {g: i for i, g in enumerate(genes)}
    n = len(genes)
    S = np.column_stack([pd.to_numeric(pred[c], errors="coerce").to_numpy(dtype=float) for c in cats])
    S = np.where(np.isfinite(S), S, np.nanmedian(S, axis=0))
    lab = labels[labels["MSU_ID"].isin(gidx)].drop_duplicates("MSU_ID")
    si = lab["MSU_ID"].map(gidx).to_numpy(dtype=int)               # the studied genes (rows of S)
    Y = np.full((n, len(cats)), np.nan)
    for j, c in enumerate(cats):
        if c in lab.columns:
            Y[si, j] = (pd.to_numeric(lab[c], errors="coerce").fillna(0).to_numpy() > 0).astype(float)
    is_te = (pred["TE_related"].to_numpy() == "yes") if "TE_related" in pred.columns else np.zeros(n, dtype=bool)
    symbols = pred["Symbol"].tolist() if "Symbol" in pred.columns else [""] * n
    studied = np.zeros(n, dtype=bool)
    studied[si] = True
    unst = np.flatnonzero(~studied)

    # the folds: the first layer's own, so a held-out gene is held out in both layers
    fold = np.full(n, -1)
    ff = rp._read_out(ens / "ensemble_folds.csv")
    if ff is not None and len(ff):
        m = ff["MSU_ID"].map(gidx)
        ok = m.notna().to_numpy()
        fold[m[ok].astype(int).to_numpy()] = pd.to_numeric(ff["Fold"][ok], errors="coerce").fillna(-1).to_numpy(dtype=int)
        no_fold = int((fold[si] < 0).sum())
        if no_fold:
            raise rp.PipelineError(f"{no_fold} studied genes have no fold in ensemble_folds.csv: the labels changed after "
                                   "the first layer ran; run rice_ensemble.py again")
        fold_src = "the first layer's folds (ensemble_folds.csv)"
    else:
        K = max(2, args.cv_folds)
        fold[si] = RE.gene_folds(Y[si], K, args.seed) + 1
        fold_src = (f"{K} new folds made here (no ensemble_folds.csv: the first layer is older than 2026-11-20; "
                    "run rice_ensemble.py again to share its folds)")
    folds = sorted(set(int(f) for f in fold[si]))
    log("layer2", f"{len(si):,} studied genes, {len(unst):,} unstudied; {len(cats)} categories with a first-layer score; "
                  f"{len(folds)} folds: {fold_src}")

    # the first layer's calls and per-model probabilities (to explain and compare)
    calls1 = rp._read_out(ens / "ensemble_calls.csv")
    if calls1 is None:
        calls1 = pd.DataFrame(columns=["MSU_ID", "Symbol", "Category", "Kind", "Score", "Probability",
                                       "Precision_in_testing", "Reliability", "Models_agreeing"])
    p_models = {}
    for mdl in BASE_MODELS + ["ensemble"]:
        pm = rp._read_out(ens / f"ensemble_probability_{mdl}.csv")
        if pm is not None:
            p_models[mdl] = pm.set_index("MSU_ID")
    base_here = [m for m in BASE_MODELS if m in p_models]
    cp = args.call_precision
    rng = np.random.default_rng(args.seed)
    l2.mkdir(parents=True, exist_ok=True)

    summary, val_rows, weight_rows, calls2, change_rows, done = [], [], [], [], [], {}
    final_scores = {c: S[:, j].copy() for j, c in enumerate(cats)}
    targets = [c for c in cats if c in by_target]
    for ti, t in enumerate(targets):
        t0 = time.time()
        j = cats.index(t)
        d = by_target[t]
        inputs, pairs = d["inputs"], d["pairs"]
        y = Y[:, j]
        ys = y[si].astype(int)
        n_pos = int(ys.sum())
        base_row = {"Group": groups.get(t, ""), "Category": t, "Studied_genes": int(len(si)), "Known_genes": n_pos,
                    "Pair_rules": len(pairs), "Single_links": len(d["rules"]) - len(pairs),
                    "Rules": "; ".join(d["rules"])}
        if n_pos < MIN_KNOWN or len(ys) - n_pos < MIN_KNOWN:
            summary.append({**base_row, "Kept": "no", "Why": f"not tested: fewer than {MIN_KNOWN} known genes"})
            log("layer2", f"{t}: fewer than {MIN_KNOWN} known genes; not tested")
            continue
        cols = [j] + [cats.index(a) for a in inputs]
        L = RE.logit(S[:, cols])
        pair_idx = [(1 + inputs.index(a), 1 + inputs.index(b)) for a, b in pairs]
        terms = [OWN] + inputs + [f"{a} and {b} both high" for a, b in pairs]
        oof = np.full(n, np.nan)
        unk = np.zeros(len(unst))
        C = np.zeros((n, len(terms)))
        W, B = [], []
        for f in folds:
            te = si[fold[si] == f]
            tr = si[fold[si] != f]
            if not len(te):
                continue
            Z = design(L, pair_idx, tr)
            b, w = RE.nn_logistic(Z[tr], y[tr])
            zl = b + Z @ w
            oof[te] = RE.expit(zl[te])
            unk += RE.expit(zl[unst]) / len(folds)
            C[te] = Z[te] * w
            C[unst] += Z[unst] * w / len(folds)
            W.append(w)
            B.append(b)
        s1 = S[:, j]
        m1 = rp._rank_metrics(ys, s1[si])
        m2 = rp._rank_metrics(ys, oof[si])
        test = f"{len(folds)}-fold cross-validation"
        val_rows += [{"Category": t, "Test": test, "Model": "first layer", **m1},
                     {"Category": t, "Test": test, "Model": "second layer", **m2}]
        ap1, ap2 = ap(ys, s1[si]), ap(ys, oof[si])
        gain = ap2 - ap1
        support, lo, hi = boot_gain(ys, s1[si], oof[si], args.boot, rng)
        better, tested = 0, 0
        for f in folds:
            sel = fold[si] == f
            if 0 < ys[sel].sum() < sel.sum():
                tested += 1
                better += ap(ys[sel], oof[si][sel]) > ap(ys[sel], s1[si][sel])
        kept = bool(gain >= args.min_gain and np.isfinite(support) and support >= args.min_support)
        if kept:
            why = f"kept: AUPRC {gain:+.3f}, better in {100 * support:.0f}% of {args.boot:,} resamples"
        elif gain < args.min_gain:
            why = f"not kept: AUPRC {gain:+.3f} (needs a gain of at least {args.min_gain:.3f})"
        else:
            why = (f"not kept: AUPRC {gain:+.3f} but better in only {100 * support:.0f}% of the resamples "
                   f"(needs {100 * args.min_support:.0f}%)")
        Wm, Ws = np.mean(np.vstack(W), axis=0), np.std(np.vstack(W), axis=0)
        tot = float(Wm.sum())
        pct = 100 * Wm / tot if tot > 0 else np.zeros_like(Wm)
        for k, term in enumerate(terms):
            kind = "own score" if k == 0 else ("both high (pair rule)" if k > len(inputs) else "category score")
            weight_rows.append({"Category": t, "Term": term, "Kind": kind, "Weight": round(float(Wm[k]), 4),
                                "Weight_SD_over_folds": round(float(Ws[k]), 4), "Percent": round(float(pct[k]), 1),
                                "Second_layer_kept": "yes" if kept else "no"})
        rule_terms = sorted(((terms[k], pct[k]) for k in range(1, len(terms)) if pct[k] >= 0.5), key=lambda kv: -kv[1])
        # first-layer calls of this target, and its probabilities
        c1 = calls1[calls1["Category"] == t]
        c1_idx = {g: r for g, r in zip(c1["MSU_ID"], c1.to_dict("records"))}
        if "ensemble" in p_models and t in p_models["ensemble"].columns:
            p1 = pd.to_numeric(p_models["ensemble"][t].reindex(genes), errors="coerce").to_numpy(dtype=float)
        else:
            p1 = isotonic(s1[si], ys).predict(s1)
        row = {**base_row,
               "AUROC_first_layer": m1["AUROC"], "AUROC_second_layer": m2["AUROC"],
               "AUPRC_first_layer": round(ap1, 4), "AUPRC_second_layer": round(ap2, 4),
               "AUPRC_vs_random_first_layer": m1["AUPRC_vs_random"], "AUPRC_vs_random_second_layer": m2["AUPRC_vs_random"],
               "AUPRC_gain": round(gain, 4), "Gain_CI_low": round(lo, 4) if np.isfinite(lo) else np.nan,
               "Gain_CI_high": round(hi, 4) if np.isfinite(hi) else np.nan,
               "Bootstrap_support": round(support, 3) if np.isfinite(support) else np.nan,
               "Folds_better": f"{better}/{tested}", "Kept": "yes" if kept else "no", "Why": why,
               "Min_gain": args.min_gain, "Min_support": args.min_support, "Bootstrap_rounds": args.boot,
               "Weight_own_score_pct": round(float(pct[0]), 1),
               "Rule_weights": "; ".join(f"{k} {v:.0f}%" for k, v in rule_terms),
               "New_genes_called_first_layer": int((c1["Kind"] == "prediction").sum()) if len(c1) else 0}
        if kept:
            final = oof.copy()
            final[unst] = unk
            iso = isotonic(oof[si], ys)
            p2 = iso.predict(final)
            prec = rp._est_precision(final, rp._precision_curve(ys, oof[si]))
            final_scores[t] = final
            sel = np.flatnonzero((p2 >= cp) & (y != 1) & ~is_te)
            c2_set = set()
            for g in sel:
                gid = genes[g]
                c2_set.add(gid)
                pct_g, _ = RE.shares(C[g], terms)
                rules_only = {k: v for k, v in pct_g.items() if k != OWN}
                r1 = c1_idx.get(gid, {})
                pm = {m: model_p(p_models[m], gid, t) for m in base_here}
                agree = sum(v >= cp for v in pm.values() if np.isfinite(v))
                calls2.append({
                    "MSU_ID": gid, "Symbol": symbols[g], "Category": t,
                    "Kind": "prediction" if np.isnan(y[g]) else "additional (gene already studied for something else)",
                    "Score": round(float(final[g]), 4), "Probability": round(float(p2[g]), 3),
                    "Precision_in_testing": round(float(prec[g]), 3),
                    "Reliability": "High" if p2[g] >= 0.7 else "Medium",
                    "Models_agreeing": f"{agree}/{len(base_here)}" if base_here else "",
                    **{f"{MODEL_LABEL[m]}_probability": round(pm[m], 3) if np.isfinite(pm[m]) else np.nan
                       for m in base_here},
                    "Main_data_type": r1.get("Main_data_type", ""), "Formula_breakdown": r1.get("Formula_breakdown", ""),
                    "Network_breakdown": r1.get("Network_breakdown", ""), "Model_shares": r1.get("Model_shares", ""),
                    "Layer": "second layer", "First_layer_probability": round(float(p1[g]), 3) if np.isfinite(p1[g]) else np.nan,
                    "First_layer_call": "yes" if gid in c1_idx else "no",
                    "Rule_breakdown": RE.fmt_shares(pct_g, top=5),
                    "Main_rule_input": max(rules_only, key=rules_only.get) if rules_only else ""})
            c1_set = set(c1_idx)
            for gid in sorted(c1_set | c2_set):
                g = gidx[gid]
                ch = "added" if gid not in c1_set else ("dropped" if gid not in c2_set else "in both")
                pct_g, _ = RE.shares(C[g], terms)
                change_rows.append({"MSU_ID": gid, "Symbol": symbols[g], "Category": t, "Change": ch,
                                    "Kind": "prediction" if np.isnan(y[g]) else "additional (gene already studied for something else)",
                                    "First_layer_probability": round(float(p1[g]), 3) if np.isfinite(p1[g]) else np.nan,
                                    "Second_layer_probability": round(float(p2[g]), 3),
                                    "Rule_breakdown": RE.fmt_shares(pct_g, top=5)})
            new2 = [c for c in calls2 if c["Category"] == t and c["Kind"] == "prediction"]
            pred1 = {g for g, r in c1_idx.items() if r.get("Kind") == "prediction"}
            pred2 = {c["MSU_ID"] for c in new2}
            row.update({"New_genes_called_second_layer": len(pred2), "Calls_added": len(pred2 - pred1),
                        "Calls_dropped": len(pred1 - pred2)})
        else:
            row.update({"New_genes_called_second_layer": row["New_genes_called_first_layer"], "Calls_added": 0,
                        "Calls_dropped": 0})
        summary.append(row)
        done[t] = {"kept": kept, "pct": dict(zip(terms, pct)), "inputs": inputs}
        log("layer2", f"{ti + 1:2d}/{len(targets)} {t:32s} {len(pairs)} pair + {len(d['rules']) - len(pairs)} single  "
                      f"AUPRC {ap1:.3f} -> {ap2:.3f} ({gain:+.3f}; wins in {100 * support:.0f}% of resamples, "
                      f"{better}/{tested} folds)  {'KEPT' if kept else 'not kept'}  ({time.time() - t0:.0f} s)")

    # ---------------- the final calls: second layer where kept, first layer elsewhere
    kept_t = {t for t, v in done.items() if v["kept"]}
    first = calls1[~calls1["Category"].isin(kept_t)].copy()
    first["Layer"] = "first layer"
    first["First_layer_probability"] = first["Probability"]
    first["First_layer_call"] = "yes"
    allc = pd.concat([first, pd.DataFrame(calls2)], ignore_index=True, sort=False)
    if len(allc):
        allc["_p"] = pd.to_numeric(allc["Probability"], errors="coerce")
        allc["_s"] = pd.to_numeric(allc["Score"], errors="coerce")
        order = {c: i for i, c in enumerate(cats)}
        allc["_o"] = allc["Category"].map(order)
        allc = allc.sort_values(["_o", "_p", "_s"], ascending=[True, False, False]).drop(columns=["_o", "_p", "_s"])
    rp.save_csv(allc, l2 / "layer2_calls.csv")
    out_pred = pred[[c for c in ("MSU_ID", "Symbol", "TE_related") if c in pred.columns]].copy()
    for c in cats:
        out_pred[c] = np.round(final_scores[c], 6) if c in kept_t else pred[c]
    found = {}
    for g, c, p in zip(allc.get("MSU_ID", []), allc.get("Category", []), allc.get("Probability", [])):
        try:
            found.setdefault(g, []).append((float(p), c))
        except (TypeError, ValueError):
            pass
    out_pred["Predicted_functions"] = ["; ".join(f"{c} ({p:.2f})" for p, c in sorted(found.get(g, []), reverse=True)[:3])
                                       for g in genes]
    out_pred["All_calls"] = ["; ".join(f"{c} ({p:.2f})" for p, c in sorted(found.get(g, []), reverse=True)) for g in genes]
    rp.save_csv(out_pred, l2 / "layer2_predictions.csv")
    summ = pd.DataFrame(summary)
    rp.save_csv(summ, l2 / "layer2_summary.csv")
    rp.save_csv(pd.DataFrame(val_rows), l2 / "layer2_validation.csv")
    rp.save_csv(pd.DataFrame(weight_rows), l2 / "layer2_weights.csv")
    ch = pd.DataFrame(change_rows)
    if len(ch):
        ch = ch.sort_values(["Category", "Change", "Second_layer_probability"], ascending=[True, True, False])
    rp.save_csv(ch, l2 / "layer2_changes.csv")
    for r in rule_rows:          # the weight of each rule's own input in its target's second layer
        v = done.get(r["Target"])
        if r["Status"] == "used" and v:
            term = f"{r['If_A']} and {r['And_B']} both high" if r["And_B"] else r["If_A"]
            r["Weight_percent"] = round(float(v["pct"].get(term, np.nan)), 1)
            r["Target_kept"] = "yes" if v["kept"] else "no"
    rp.save_csv(pd.DataFrame(rule_rows), l2 / "layer2_rules_used.csv")
    settings = {"version": __version__, "rules": str(args.rules), "min_gain": args.min_gain,
                "min_support": args.min_support, "boot": args.boot, "seed": args.seed, "folds": fold_src,
                "call_precision": cp, "hierarchy": bool(parent_of), "targets": len(targets), "kept": sorted(kept_t)}
    (l2 / "layer2_settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")

    tested = summ[summ["AUPRC_gain"].notna()] if "AUPRC_gain" in summ.columns else summ.iloc[0:0]
    n1 = int((calls1["Kind"] == "prediction").sum()) if len(calls1) else 0
    n2 = int((allc["Kind"] == "prediction").sum()) if len(allc) else 0
    log("layer2", f"second layer KEPT for {len(kept_t)} of {len(tested)} targets with rules"
                  + (f" (median AUPRC gain of the kept {np.median(tested[tested['Kept'] == 'yes']['AUPRC_gain']):+.3f})"
                     if len(kept_t) else "")
                  + f"; median gain over all tested targets {np.median(tested['AUPRC_gain']) if len(tested) else np.nan:+.3f}")
    if len(kept_t):
        log("layer2", "kept: " + ", ".join(f"{r['Category']} {r['AUPRC_gain']:+.3f}"
                                           for _, r in tested[tested["Kept"] == "yes"].iterrows()))
    added = int(ch["Change"].eq("added").sum()) if len(ch) else 0
    dropped = int(ch["Change"].eq("dropped").sum()) if len(ch) else 0
    log("layer2", f"new-gene calls: first layer {n1:,} -> final {n2:,} (second layer added {added:,} and dropped "
                  f"{dropped:,} gene-category calls, all kinds) -> {l2}/   ({(time.time() - t_start) / 60:.1f} min)")
    log("layer2", "final calls: layer2/layer2_calls.csv; draw the figures with:  Rscript rice_figures.R")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--pipeline", default=str(HERE / "rice_pipeline.py"))
    own.add_argument("--rules", default="data/layer2_rules.tsv")
    own.add_argument("--min-gain", type=float, default=0.005)
    own.add_argument("--min-support", type=float, default=0.95)
    own.add_argument("--boot", type=int, default=1000)
    own.add_argument("--no-hierarchy", action="store_true")
    own.add_argument("--check", action="store_true")
    own.add_argument("-h", "--help", action="store_true")
    mine, rest = own.parse_known_args(argv)
    if mine.help:
        print(__doc__)
        print("options of this script:\n"
              "  --rules PATH        the rules (default data/layer2_rules.tsv)\n"
              "  --min-gain X        smallest AUPRC gain that keeps a target's second layer (default 0.005)\n"
              "  --min-support X     share of bootstrap resamples it must win (default 0.95)\n"
              "  --boot N            bootstrap resamples (default 1000)\n"
              "  --no-hierarchy      labels as they are (only if rice_ensemble.py also ran with it)\n"
              "  --check             only check the rule names against the categories file\n"
              "  --pipeline PATH     rice_pipeline.py to use (default: next to this script)\n"
              "and any option of rice_pipeline.py: --out-dir, --categories, --call-precision, --seed ...")
        return 0
    pipe = Path(mine.pipeline)
    if not pipe.exists() and Path("rice_pipeline.py").exists():
        pipe = Path("rice_pipeline.py")
    rp = RE.load_pipeline(pipe)
    parser = rp.build_parser()
    args = parser.parse_args(["function"] + rest)
    rp.resolve_paths(args, parser)
    args.rules, args.min_gain, args.min_support = mine.rules, mine.min_gain, mine.min_support
    args.boot, args.no_hierarchy, args.check = mine.boot, mine.no_hierarchy, mine.check
    rp.MONITOR.out_dir = None          # leave the pipeline's run status alone
    print(f"rice_layer2 {__version__} with rice_pipeline {getattr(rp, '__version__', '?')}", flush=True)
    try:
        if args.check:
            return check(rp, args)
        run(rp, args)
    except (rp.MissingDependency, rp.PipelineError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again (it takes a few minutes).", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
