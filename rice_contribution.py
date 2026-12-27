#!/usr/bin/env python3
"""
rice_contribution.py - how much each data type (co-expression, STRING links, promoter motifs, ...)
adds to each function category, for LEARNING and for PREDICTION.

It uses rice_pipeline.py (same folder) as a library and does not change it or any of its outputs.
Run it after the pipeline's function step, from ~/rice_pipeline:

    python rice_contribution.py                       # every modelled category
    python rice_contribution.py --drop-one            # also retrain without each data type (slower)
    python rice_contribution.py --function-categories "drought,salt"
    (any rice_pipeline.py option works too, e.g. --out-dir output --fn-trees 200 --seed 0)

LEARNING (cross-validation on the studied genes, the same folds and settings as the function step):
  the drop in AUPRC when one data type's values are scrambled among the test genes (grouped
  permutation, averaged over --contrib-repeats scrambles, with a bootstrap 95% interval), and with
  --drop-one the drop when the model is retrained without that data type.
PREDICTION (the final model on every label, as in the function step):
  for every confident call (precision in testing >= --call-precision), how much the score falls when
  the gene's values of one data type are swapped for those of random genes.

Writes (in the output folder):
  function_contribution.csv        per category and data type: learning drop and share (%),
                                   prediction share (%), accuracy of the data type alone
  function_call_contributions.csv  per confident call: the score drop for each data type and the
                                   data type that mattered most
Then draw them with:  Rscript rice_figures.R
"""
import argparse
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "2026-11-16"
REPEATS = 3     # scrambles per data type (averaged)
BOOT = 200      # bootstrap rounds for the 95% interval of each learning drop


def load_pipeline(path: Path):
    if not path.exists():
        sys.exit(f"ERROR: {path} not found - put rice_contribution.py next to rice_pipeline.py "
                 "or give --pipeline /path/to/rice_pipeline.py")
    spec = importlib.util.spec_from_file_location("rice_pipeline", path)
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    return rp


def source_columns(inp, lf, sources) -> dict:
    """Where each data type sits in the pipeline's all-data design matrix: _design stacks every static
    block (in the order of the sources) and then every guilt-by-association group (same order)."""
    ranges, offset = [], 0
    for _, st, _ in sources:
        r = []
        for b in st:
            w = inp.static[b][0].shape[1]
            r.append(np.arange(offset, offset + w))
            offset += w
        ranges.append(r)
    cols = {}
    for (label, _, gl), r in zip(sources, ranges):
        for g in gl:
            w = lf[g][0].shape[1]
            r.append(np.arange(offset, offset + w))
            offset += w
        cols[label] = np.concatenate(r) if r else np.zeros(0, dtype=int)
    return cols


def ap_fast(y, s) -> float:
    """Average precision without tie grouping (bootstrap rounds; the scores are continuous)."""
    ys = y[np.argsort(-s, kind="stable")]
    hits = np.flatnonzero(ys == 1)
    if not len(hits):
        return float("nan")
    return float(np.mean(np.arange(1, len(hits) + 1) / (hits + 1)))


def setup(rp, args):
    """The function step's inputs: labels, the categories it modelled and the data types."""
    out = Path(args.out_dir)
    labels, cats = rp._read_out(out / "function_labels.csv"), rp._read_out(out / "function_categories.csv")
    if labels is None or cats is None:
        raise rp.MissingDependency("no function labels yet; run the pipeline's labels and function steps first")
    rp.require_files("contribution", [("gene BED file (run the bed step)", args.bed)])
    genes = rp.read_bed(args.bed).drop_duplicates("Gene_ID")["Gene_ID"].tolist()
    modelled = [c for c, m in zip(cats["Category"], cats["Modelled"]) if m == "yes" and c in labels.columns]
    if args.function_categories:
        wanted = [c.strip() for c in args.function_categories.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in set(cats["Category"])]
        if unknown:
            raise rp.PipelineError(f"--function-categories: no category named {unknown}; "
                                   f"see {out / 'function_categories.csv'}")
        modelled = [c for c in modelled if c in wanted]
    if not modelled:
        raise rp.MissingDependency("no modelled function category (see function_categories.csv)")
    inp = rp.load_function_inputs(args, genes)
    sources = inp.sources()
    if len(sources) < 2:
        raise rp.MissingDependency("fewer than two data types are available, so there is nothing to compare")
    return out, labels, modelled, inp, sources


def contribution(rp, args) -> None:
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    log = rp.log
    out, labels, modelled, inp, sources = setup(rp, args)
    names = [label for label, _, _ in sources]
    blocks = [b for _, st, _ in sources for b in st]
    groups = [g for _, _, gl in sources for g in gl]
    coverage = {label: inp.coverage(st, gl) for label, st, gl in sources}
    lab = labels[labels["MSU_ID"].isin(inp.index)].reset_index(drop=True)
    li = lab["MSU_ID"].map(inp.index).to_numpy(dtype=int)
    te = rp.te_loci(args.locus_info)
    is_te = np.array([g in te for g in inp.genes])
    donors = np.flatnonzero(~is_te)
    symbols = {}
    funrice = rp._read_out(out / "funricegenes_by_gene.csv")
    if funrice is not None:
        symbols = {g: s.split(";")[0].strip() for g, s in zip(funrice["MSU_ID"], funrice["Gene_symbols"]) if s}
    val = rp._read_out(out / "function_validation.csv")
    alone, before = {}, {}
    if val is not None:
        cvv = val[val["Test"].str.endswith("fold cross-validation")]
        for c, m, a, r in zip(cvv["Category"], cvv["Model"], cvv["AUPRC"], cvv["AUPRC_vs_random"]):
            if m == rp.ALL_DATA:
                before[c] = float(a)
            elif m.endswith(" only"):
                alone[(c, m[:-5])] = float(r)
    reps, boot = max(1, args.contrib_repeats), max(0, args.contrib_boot)
    fits_per_cat = args.cv_folds * (1 + (len(names) if args.drop_one else 0)) + 1
    log("contribution", f"{len(modelled)} categories x {len(names)} data types: {', '.join(names)}")
    log("contribution", f"the function step's {args.cv_folds}-fold cross-validation, each data type scrambled "
                        f"{reps} time(s)" + ("; also retrained without each data type (--drop-one)"
                                             if args.drop_one else "")
                        + f": {len(modelled) * fits_per_cat:,} models to fit")
    prog = rp.Progress("contribution", len(modelled) * fits_per_cat, "models fitted")
    rng = np.random.default_rng(args.seed)
    rows, call_rows, fitted = [], [], 0
    for ci, c in enumerate(modelled):
        y = np.full(inp.n, np.nan)
        y[li] = lab[c].astype(float).to_numpy()
        known_idx = np.flatnonzero(~np.isnan(y))
        n_pos = int(np.nansum(y))
        folds = min(args.cv_folds, n_pos, len(known_idx) - n_pos)
        if folds < 2:
            log("contribution", f"{c}: too few genes on one side to test; skipped")
            continue
        oof = np.full(inp.n, np.nan)
        scr = {k: np.full((reps, inp.n), np.nan) for k in names}
        without = {k: np.full(inp.n, np.nan) for k in names} if args.drop_one else {}
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.seed)
        for tr, te_ in skf.split(known_idx, y[known_idx]):
            tr_i, te_i = known_idx[tr], known_idx[te_]
            y_vis = y.copy()
            y_vis[te_i] = np.nan                    # hide the test genes' labels, as in the function step
            lf = rp.label_features(inp, y_vis)
            cols = source_columns(inp, lf, sources)
            X_tr, X_te = rp._design(inp, lf, blocks, groups, tr_i), rp._design(inp, lf, blocks, groups, te_i)
            model = rp._fit_classifier(X_tr, y[tr_i], args)
            oof[te_i] = model.predict_proba(X_te)[:, 1]
            fitted += 1
            for k, idx in cols.items():
                if not len(idx):
                    continue
                for r in range(reps):
                    Xp = X_te.copy()
                    Xp[:, idx] = X_te[rng.permutation(len(te_i))][:, idx]
                    scr[k][r, te_i] = model.predict_proba(Xp)[:, 1]
            if args.drop_one:
                for k, idx in cols.items():
                    keep = np.setdiff1d(np.arange(X_tr.shape[1]), idx)
                    m1 = rp._fit_classifier(X_tr[:, keep], y[tr_i], args)
                    without[k][te_i] = m1.predict_proba(X_te[:, keep])[:, 1]
                    fitted += 1
            prog.update(done=fitted, note=f"category {ci + 1}/{len(modelled)}: {c}")
        yk = y[known_idx].astype(int)
        s_all = oof[known_idx]
        ap_all = float(average_precision_score(yk, s_all))
        auc_all = float(roc_auc_score(yk, s_all))
        if c in before and abs(before[c] - ap_all) > 0.01:
            log("contribution", f"note: {c}: AUPRC {ap_all:.3f} here, {before[c]:.3f} in the function step "
                                "(data or settings changed since); the shares are still comparable")
        picks = [b for b in (rng.integers(0, len(yk), len(yk)) for _ in range(boot)) if 0 < yk[b].sum() < len(b)]
        learn = {}
        for k in names:
            sk = scr[k][:, known_idx]
            if np.isnan(sk).all():
                continue
            ap_s = float(np.mean([average_precision_score(yk, sk[r]) for r in range(reps)]))
            auc_s = float(np.mean([roc_auc_score(yk, sk[r]) for r in range(reps)]))
            lo = hi = float("nan")
            if picks:
                diffs = [ap_fast(yk[b], s_all[b]) - float(np.mean([ap_fast(yk[b], sk[r][b]) for r in range(reps)]))
                         for b in picks]
                lo, hi = (float(v) for v in np.percentile(diffs, [2.5, 97.5]))
            learn[k] = {"AUPRC_scrambled": ap_s, "AUPRC_drop": ap_all - ap_s, "lo": lo, "hi": hi,
                        "AUROC_drop": auc_all - auc_s}
            if args.drop_one:
                ap_w = float(average_precision_score(yk, without[k][known_idx]))
                learn[k]["AUPRC_without"] = ap_w
                learn[k]["AUPRC_drop_without"] = ap_all - ap_w
        pos_learn = {k: max(v["AUPRC_drop"], 0.0) for k, v in learn.items()}
        tot_learn = sum(pos_learn.values())
        clear = any(np.isfinite(v["lo"]) and v["lo"] > 0 for v in learn.values()) if picks else tot_learn > 0
        if not clear:      # every loss is within noise: shares of noise would mislead
            tot_learn = 0.0
            log("contribution", f"{c}: no data type's loss is clearly above 0 (95% intervals); learning shares left empty")

        # prediction: the final model on every label, as in the function step
        lf = rp.label_features(inp, y)
        cols = source_columns(inp, lf, sources)
        X = rp._design(inp, lf, blocks, groups)
        model = rp._fit_classifier(X[known_idx], y[known_idx], args)
        fitted += 1
        prog.update(done=fitted, note=f"category {ci + 1}/{len(modelled)}: {c}")
        s = model.predict_proba(X)[:, 1]
        curve = rp._precision_curve(yk, s_all)
        pool = np.flatnonzero(np.isnan(y) & ~is_te)
        prec = rp._est_precision(s[pool], curve)
        sel = prec >= args.call_precision
        called, called_p = pool[sel], prec[sel]
        contrib = {}
        if len(called):
            Xc = X[called]
            for k, idx in cols.items():
                if not len(idx):
                    continue
                acc = np.zeros(len(called))
                for r in range(reps):
                    Xp = Xc.copy()
                    Xp[:, idx] = X[rng.choice(donors, len(called))][:, idx]
                    acc += model.predict_proba(Xp)[:, 1]
                contrib[k] = s[called] - acc / reps
        main_of = {}
        if contrib:
            keys = list(contrib)
            mat = np.vstack([contrib[k] for k in keys])
            best = np.argmax(mat, axis=0)
            for j, g in enumerate(called):
                main = keys[best[j]] if mat[best[j], j] > 0 else "none"
                main_of[g] = main
                call_rows.append({"MSU_ID": inp.genes[g], "Symbol": symbols.get(inp.genes[g], ""), "Category": c,
                                  "Score": round(float(s[g]), 4), "Precision_in_testing": round(float(called_p[j]), 3),
                                  "Main_data_type": main, **{k: round(float(contrib[k][j]), 4) for k in keys}})
        pos_pred = {k: float(np.mean(np.maximum(v, 0.0))) for k, v in contrib.items()}
        tot_pred = sum(pos_pred.values())
        mains = Counter(main_of.values())
        for k in names:
            row = {"Category": c, "Data_type": k, "Genes_with_data": coverage[k], "Known_genes": n_pos,
                   "AUPRC_alone_vs_random": alone.get((c, k), np.nan), "AUPRC_all_data": round(ap_all, 4),
                   "AUROC_all_data": round(auc_all, 4)}
            if k in learn:
                v = learn[k]
                row.update({"AUPRC_scrambled": round(v["AUPRC_scrambled"], 4), "AUPRC_drop": round(v["AUPRC_drop"], 4),
                            "AUPRC_drop_CI_low": round(v["lo"], 4), "AUPRC_drop_CI_high": round(v["hi"], 4),
                            "AUROC_drop": round(v["AUROC_drop"], 4),
                            "Learning_share_pct": round(100 * pos_learn[k] / tot_learn, 1) if tot_learn > 0 else np.nan})
                if args.drop_one:
                    row.update({"AUPRC_without": round(v["AUPRC_without"], 4),
                                "AUPRC_drop_without": round(v["AUPRC_drop_without"], 4)})
            row.update({"Called_genes": len(called),
                        "Mean_score_drop_in_calls": round(float(np.mean(contrib[k])), 4) if k in contrib else np.nan,
                        "Prediction_share_pct": (round(100 * pos_pred[k] / tot_pred, 1) if tot_pred > 0 else 0.0)
                        if k in pos_pred else np.nan,
                        "Calls_mainly_from_it": mains.get(k, 0)})
            rows.append(row)
        top_l = max(pos_learn, key=pos_learn.get) if tot_learn > 0 else "-"
        top_p = max(pos_pred, key=pos_pred.get) if tot_pred > 0 else "-"
        log("contribution", f"{c:28s} learning: {top_l} ({100 * pos_learn.get(top_l, 0) / tot_learn if tot_learn else 0:.0f}%)"
                            f"   prediction ({len(called)} calls): {top_p}"
                            f" ({100 * pos_pred.get(top_p, 0) / tot_pred if tot_pred else 0:.0f}%)")
    if not rows:
        raise rp.MissingDependency("no category could be tested")
    table = pd.DataFrame(rows)
    rp.save_csv(table, out / "function_contribution.csv")
    calls = pd.DataFrame(call_rows)
    if len(calls):
        calls = calls.sort_values(["Category", "Precision_in_testing", "Score"], ascending=[True, False, False])
    rp.save_csv(calls, out / "function_call_contributions.csv")
    overall = table.groupby("Data_type")[["Learning_share_pct", "Prediction_share_pct"]].median()
    for k in names:
        if k in overall.index:
            log("contribution", f"median over categories  {k:24s} learning {overall.loc[k, 'Learning_share_pct']:5.1f}%"
                                f"   prediction {overall.loc[k, 'Prediction_share_pct']:5.1f}%")
    log("contribution", f"-> {out / 'function_contribution.csv'} and {out / 'function_call_contributions.csv'}")
    log("contribution", "draw the figures with:  Rscript rice_figures.R")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--pipeline", default=str(Path(__file__).resolve().parent / "rice_pipeline.py"))
    own.add_argument("--drop-one", action="store_true")
    own.add_argument("--contrib-repeats", type=int, default=REPEATS)
    own.add_argument("--contrib-boot", type=int, default=BOOT)
    own.add_argument("-h", "--help", action="store_true")
    mine, rest = own.parse_known_args(argv)
    if mine.help:
        print(__doc__)
        print("options of this script:\n  --drop-one            also retrain without each data type (slower)\n"
              f"  --contrib-repeats N   scrambles per data type (default {REPEATS})\n"
              f"  --contrib-boot N      bootstrap rounds for the 95% intervals (default {BOOT}; 0 = none)\n"
              "  --pipeline PATH       rice_pipeline.py to use (default: next to this script)\n"
              "and any option of rice_pipeline.py (python rice_pipeline.py --help)")
        return 0
    pipe = Path(mine.pipeline)
    if not pipe.exists() and Path("rice_pipeline.py").exists():
        pipe = Path("rice_pipeline.py")
    rp = load_pipeline(pipe)
    parser = rp.build_parser()
    args = parser.parse_args(["function"] + rest)
    rp.resolve_paths(args, parser)
    args.drop_one, args.contrib_repeats, args.contrib_boot = mine.drop_one, mine.contrib_repeats, mine.contrib_boot
    rp.MONITOR.out_dir = None          # leave the pipeline's run status alone
    print(f"rice_contribution {__version__} with rice_pipeline {getattr(rp, '__version__', '?')}")
    try:
        contribution(rp, args)
    except (rp.MissingDependency, rp.PipelineError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
