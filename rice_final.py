#!/usr/bin/env python3
"""
rice_final.py - the final predictions: one line for EVERY gene, with a best guess, how sure it is, the
evidence and a short abstract (version 2 rules, 2026-11-25).

THE RULES (yours, 2026-11-22/23)
  1. The first layer decides. rice_ensemble.py (trees, formula, network, GNN and their mix) gives every gene
     a probability for every category. A call is a probability >= --call-precision (default 0.5; High
     >= 0.7), never for a category the gene is already known for, never for a transposon-related gene.
  2. Layer 2 only breaks near-ties. rice_layer2.py (your combo rules) never adds or removes a call. When a
     gene's best specific categories lie within --tie-margin (default 0.05) of each other in first-layer
     probability, they are put in the order of the second layer's probability. Where the second layer was
     not kept for a category, its probability is the first layer's, so the order stays.
  3. Every gene gets a best guess, at the specific level: the specific category ('sub' in the categories
     file) with the highest first-layer probability, ties as in rule 2. It goes one step narrower (fungal
     disease under disease resistance) when the narrower category keeps at least --descend (default 0.8,
     80%) of the probability.
  4. The general category only when the data are very weak: when even the best specific category has a
     probability below --weak-p (default 0.05) or below --weak-lift (default 2) times its share among the
     studied genes (about no better than chance), the guess falls back to the general category with the
     highest probability, marked 'General only'. When that general category is very weak too, the gene is
     marked 'No clear signal' and the closest specific category is shown as a lean, not a prediction.
     Near-ties (rule 2) are only looked at between categories that are not very weak.
  5. Names: general -> specific, never '(any)': 'abiotic stress -> drought'.
  6. Every gene gets a short abstract: what the gene is, the best guess and how sure, the evidence behind it,
     how well that category is predicted in testing, other calls, cautions, and what papers already say.

WHAT THE NUMBERS MEAN
  Probability       the first layer's score turned into a probability by isotonic calibration on the
                    cross-validated scores of the studied genes: of the studied genes that scored like this
                    gene, this share was truly known for the category. Studied genes' own scores are
                    cross-validated (their labels were hidden), unstudied genes get the mean of the 5 fold
                    models.
  Precision_in_testing  of the studied genes that scored at least as high, the share truly known (at least
                    the top 10, so one lucky gene does not decide it). Usually a little higher than the
                    probability, because it pools every gene above.
  Lift_vs_chance    Probability / share of the studied genes known for the category. 1 = chance.
  Confidence        High (>= 0.7), Call (>= 0.5), Best guess (below the call line: a lead to test),
                    General only (rule 4: no specific category stands out, the general one does),
                    No clear signal (not even the general category is above chance: the closest specific
                    category is shown, but it is not a prediction), Not predicted (transposon-related).

OUTPUTS (output/final/)
  final_predictions_all_genes.csv   one row per gene (every MSU locus in the gene BED file)
  final_predictions_all_genes.xlsx  the same, with a sheet 'How to read' (skip with --no-excel)
  final_calls.csv                   the final calls (= the first layer's), the columns of
                                    layer2_calls.csv plus Category_path, so figures and examples read it as is
  final_tiebreaks.csv               every gene where layer 2 was consulted: the tied categories, both
                                    layers' probabilities, and whether the order changed
  final_summary.csv                 genes per confidence level and per best-guess category
  final_columns.csv                 what every column means
  final_calibration.csv             is a probability of 0.7 right 70% of the time? Checked on the studied genes
                                    with the calibration cross-fitted (fitted on 4/5, checked on the other 1/5)
  final_top_candidates.csv          per specific category, the strongest new predictions (High calls), with the
                                    data types behind each (your rule: two independent data types)

    cd ~/rice_pipeline
    python rice_final.py              # after rice_layer2.py; a few minutes (the evidence needs the inputs)
    python rice_final.py --no-evidence --no-excel     # quick: no evidence text, no Excel file
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rice_ensemble as RE  # noqa: E402  (same folder: hierarchy helpers, pipeline loader)

__version__ = "2026-11-25"
NOT_CAT = {"MSU_ID", "Symbol", "TE_related", "Predicted_functions", "All_calls"}
ARROW = " → "
CALL_COLUMNS = ["MSU_ID", "Symbol", "Category", "Kind", "Score", "Probability", "Precision_in_testing",
                "Reliability", "Models_agreeing", "Trees_probability", "Formula_probability", "Network_probability",
                "GNN_probability", "Main_data_type", "Formula_breakdown", "Network_breakdown", "Model_shares",
                "Layer", "First_layer_probability", "First_layer_call", "Rule_breakdown", "Main_rule_input"]

COLUMNS = [
    ("MSU_ID", "MSU locus"),
    ("Symbol", "gene symbol from funRiceGenes (first one), if any"),
    ("Annotation", "MSU annotation of the locus"),
    ("Status", "studied (papers link it to a function), studied (no category matched), not studied, or "
               "transposon-related"),
    ("Known_functions", "what papers already say, as general -> specific (studied genes)"),
    ("Best_guess", "the predicted function, general -> specific (rules 3 and 4)"),
    ("Best_guess_category", "the same, as the category's name in the categories file"),
    ("Best_guess_level", "specific, general (fallback, rule 4), or specific (no clear signal)"),
    ("Probability", "first-layer probability of the best guess (calibrated on studied genes)"),
    ("Precision_in_testing", "share of studied genes scoring at least as high that were truly known"),
    ("Lift_vs_chance", "Probability / share of studied genes known for the category (1 = chance)"),
    ("Confidence", "High (>= 0.7), Call (>= 0.5), Best guess, General only, No clear signal, Not predicted"),
    ("Runner_up", "the next specific category and its probability"),
    ("Layer2", "not needed (no near-tie), consulted: same order, or consulted: changed the order"),
    ("Other_calls", "every other call (probability >= the call line), general -> specific (probability)"),
    ("Main_data_type", "for calls: the data type that weighs most in the first layer's formula"),
    ("Evidence", "the facts behind the best guess: known genes among its co-expression partners, STRING "
                 "partners, BLAST relatives, shared domains, promoter motifs and TF sites, nearby studied "
                 "genes, expression"),
    ("Model_test", "how well the best-guess category is predicted in testing (cross-validation of the first "
                   "layer): AUROC, AUPRC and AUPRC of a random ranking"),
    ("Caution", "reasons to be careful, if any"),
    ("Abstract", "all of the above in a few sentences"),
]


# ------------------------------------------------------------------ small helpers -------------------
def read_levels(path) -> dict:
    """category -> 'general' or 'sub' from the categories file's 'level' column; without one, a name ending
    in '(any)' is general."""
    out, head = {}, None
    p = Path(path) if path else None
    if p is not None and p.exists():
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = [x.strip() for x in line.split("\t")]
            if head is None:
                if parts[0].lower() == "category" and len(parts) > 1 and parts[1].lower() == "pattern":
                    head = [x.lower() for x in parts]
                    continue
                break
            if "level" in head:
                i = head.index("level")
                if len(parts) > i and parts[i]:
                    out[parts[0]] = "general" if parts[i].lower().startswith("gen") else "sub"
    return out


def plain(c) -> str:
    """the name without '(any)'"""
    c = str(c)
    return c[:-6].rstrip() if c.endswith("(any)") else c


_PATHS = {}


def path_of(c, parent_of) -> str:
    """general -> ... -> specific, without '(any)'"""
    if c not in _PATHS:
        chain = [c] + RE.ancestors(c, parent_of)
        _PATHS[c] = ARROW.join(plain(x) for x in reversed(chain))
    return _PATHS[c]


def num(df, col, default=np.nan):
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float) if col in df.columns else \
        np.full(len(df), default)


def pct(x) -> str:
    if not np.isfinite(x):
        return ""
    return "over 99%" if x >= 0.995 else f"{x:.0%}" if x >= 0.01 or x == 0 else "under 1%"


_ANY = re.compile(r"\s*\(any\)")


def no_any(text) -> str:
    """category names inside free text without '(any)'"""
    return _ANY.sub("", str(text)) if text else text


# ------------------------------------------------------------------ main work -----------------------
def run(rp, args):
    log = rp.log
    t0 = time.time()
    out = Path(args.out_dir)
    ens, l2, fin = out / "ensemble", out / "layer2", out / "final"
    fin.mkdir(parents=True, exist_ok=True)

    P1t = rp._read_out(ens / "ensemble_probability_ensemble.csv")
    S1t = rp._read_out(ens / "ensemble_predictions.csv")
    if P1t is None or S1t is None:
        raise rp.MissingDependency("no first layer yet (output/ensemble/ensemble_probability_ensemble.csv): "
                                   "run rice_ensemble.py first")
    labels = rp._read_out(out / "function_labels.csv")
    if labels is None:
        raise rp.MissingDependency("no function labels (output/function_labels.csv): run the pipeline first")
    parent_of = {} if args.no_hierarchy else RE.read_hierarchy(args.categories)
    flat_labels = labels.copy()
    if parent_of:
        RE.apply_hierarchy(labels, parent_of)
    level = read_levels(args.categories)
    cats = [c for c in P1t.columns if c not in NOT_CAT]
    for c in cats:
        level.setdefault(c, "general" if str(c).endswith("(any)") else "sub")
    genes = P1t["MSU_ID"].tolist()
    gidx = {g: i for i, g in enumerate(genes)}
    n, C = len(genes), len(cats)
    cj = {c: j for j, c in enumerate(cats)}
    P1 = np.column_stack([num(P1t, c) for c in cats])
    S1 = S1t.set_index("MSU_ID").reindex(genes)
    S1 = np.column_stack([pd.to_numeric(S1[c], errors="coerce").to_numpy(dtype=float) for c in cats])
    is_te = (P1t["TE_related"].to_numpy() == "yes") if "TE_related" in P1t.columns else np.zeros(n, dtype=bool)

    lab = labels[labels["MSU_ID"].isin(gidx)].drop_duplicates("MSU_ID")
    si = lab["MSU_ID"].map(gidx).to_numpy(dtype=int)
    Y = np.full((n, C), np.nan)
    for j, c in enumerate(cats):
        if c in lab.columns:
            Y[si, j] = (pd.to_numeric(lab[c], errors="coerce").fillna(0).to_numpy() > 0).astype(float)
    studied = np.zeros(n, dtype=bool)
    studied[si] = True
    known = Y == 1
    base = np.nanmean(Y[si], axis=0) if len(si) else np.full(C, np.nan)
    log("final", f"{n:,} genes ({int(studied.sum()):,} studied, {int(is_te.sum()):,} transposon-related); "
                 f"{C} categories ({sum(level[c] == 'general' for c in cats)} general)")

    # precision in testing: the first layer's cross-validated scores of the studied genes
    PT = np.full((n, C), np.nan)
    for j in range(C):
        ok = studied & np.isfinite(S1[:, j])
        if ok.sum() >= 10 and np.nansum(Y[ok, j]) > 0:
            curve = rp._precision_curve(Y[ok, j], S1[ok, j])
            fin_s = np.isfinite(S1[:, j])
            PT[fin_s, j] = rp._est_precision(S1[fin_s, j], curve)

    # layer 2: its probability where it was kept (only to break near-ties)
    P2 = P1.copy()
    kept = []
    l2pred, l2sum = rp._read_out(l2 / "layer2_predictions.csv"), rp._read_out(l2 / "layer2_summary.csv")
    if l2pred is not None and l2sum is not None and "Kept" in l2sum.columns:
        from sklearn.isotonic import IsotonicRegression
        kept = [c for c, k in zip(l2sum["Category"], l2sum["Kept"]) if k == "yes" and c in cj and c in l2pred.columns]
        L2 = l2pred.set_index("MSU_ID").reindex(genes)
        for c in kept:
            j = cj[c]
            s2 = pd.to_numeric(L2[c], errors="coerce").to_numpy(dtype=float)
            ok = studied & np.isfinite(s2)
            if ok.sum() < 10 or np.nansum(Y[ok, j]) == 0:
                continue
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s2[ok], Y[ok, j])
            fin_s = np.isfinite(s2)
            P2[fin_s, j] = iso.predict(s2[fin_s])
        log("final", f"layer 2 kept for {len(kept)} categor{'y' if len(kept) == 1 else 'ies'}; used only to break "
                     f"near-ties (within {args.tie_margin:.2f})")
    else:
        log("final", "no layer 2 results (output/layer2/): near-ties keep the first layer's order")

    # model quality per category (first layer, cross-validation)
    model_test = {}
    val = rp._read_out(ens / "ensemble_validation.csv")
    if val is not None and len(val):
        v = val[(val["Model"] == "ensemble") & val["Test"].str.contains("fold cross-validation", regex=False)]
        for _, r in v.iterrows():
            try:
                model_test[r["Category"]] = (float(r["AUROC"]), float(r["AUPRC"]), float(r["Share_known"]))
            except (TypeError, ValueError):
                pass

    # what the first layer's calls rest on, and where tissue co-expression did not help in testing
    calls1 = rp._read_out(ens / "ensemble_calls.csv")
    main_type = {}
    if calls1 is not None and len(calls1) and "Main_data_type" in calls1.columns:
        main_type = {(g, c): t for g, c, t in zip(calls1["MSU_ID"], calls1["Category"], calls1["Main_data_type"])}
    weak_tissue = set()
    contrib = rp._read_out(out / "function_contribution.csv")
    if contrib is not None and {"Data_type", "Learning_share_pct"} <= set(contrib.columns):
        tc = contrib[contrib["Data_type"] == "tissue co-expression"]
        weak_tissue = {c for c, s in zip(tc["Category"], pd.to_numeric(tc["Learning_share_pct"], errors="coerce"))
                       if not (s > args.tissue_min_share)}

    # names, annotation, status, papers
    cards = rp._read_out(out / "gene_function_cards.csv")
    card = cards.set_index("MSU_ID") if cards is not None else None
    symbol = dict(zip(P1t["MSU_ID"], P1t["Symbol"])) if "Symbol" in P1t.columns else {}
    flab = flat_labels.drop_duplicates("MSU_ID").set_index("MSU_ID")

    def known_text(g) -> str:
        if g not in flab.index:
            return ""
        row = flab.loc[g]
        own = [x.strip() for x in str(row.get("Categories", "")).split(";") if x.strip()]
        if not own:
            own = [c for c in cats if c in flab.columns and str(row.get(c, "0")) not in ("", "0")]
        own = [c for c in own if not any(c in RE.ancestors(o, parent_of) for o in own)]   # most specific only
        return "; ".join(path_of(c, parent_of) for c in own)

    # ---- evidence: the pipeline's own plain-language reasons for one gene and one category
    ev_fn = None
    if not args.no_evidence:
        try:
            _, flab_in, _, _, inp, _ = rp._function_setup(args, step="final")
            lab_in = flab_in.copy()
            if parent_of:
                RE.apply_hierarchy(lab_in, parent_of)
            lab_in = lab_in[lab_in["MSU_ID"].isin(inp.index)].drop_duplicates("MSU_ID")
            li = lab_in["MSU_ID"].map(inp.index).to_numpy(dtype=int)
            ycache, ecache = {}, {}

            def ysym(i):
                return symbol.get(inp.genes[i]) or inp.genes[i]

            def ev_fn(g, c):
                if g not in inp.index or c not in lab_in.columns:
                    return ""
                if c not in ycache:
                    y = np.full(inp.n, np.nan)
                    y[li] = (pd.to_numeric(lab_in[c], errors="coerce").fillna(0).to_numpy() > 0).astype(float)
                    ycache[c] = y
                    known_idx = np.flatnonzero(~np.isnan(y))
                    ecache[c] = (rp._motif_enrichment(inp.motif_counts, y, known_idx)
                                 if inp.motif_counts is not None else {})
                try:
                    return rp._evidence(inp, inp.index[g], ycache[c], c, ecache[c], ysym)
                except Exception:     # one gene's evidence must never stop the table
                    return ""
            log("final", "evidence: the pipeline's inputs are loaded (co-expression, STRING, relatives, motifs ...)")
        except Exception as exc:      # inputs moved or missing: fall back to the cards' own evidence
            ev_fn = None
            log("final", f"WARNING the pipeline's inputs could not be loaded ({exc}); the evidence column "
                         "uses the gene cards instead (not specific to the predicted category)")

    def card_evidence(g) -> str:
        if card is None or g not in card.index:
            return ""
        parts = []
        for col in ("Evidence_coexpression", "Evidence_PPI", "Evidence_homology", "Evidence_TF_binding",
                    "Studied_genes_nearby"):
            if col in card.columns and str(card.at[g, col]).strip():
                parts.append(str(card.at[g, col]).strip())
        return "; ".join(parts[:3])

    anc = {j: {cj[a] for a in RE.ancestors(c, parent_of) if a in cj} for j, c in enumerate(cats)}

    def related(a, b) -> bool:
        """one category is above the other (a gene known for the lower one is known for the upper one)"""
        return a in anc[b] or b in anc[a]

    spec = [j for j, c in enumerate(cats) if level[c] != "general"]
    gen = [j for j, c in enumerate(cats) if level[c] == "general"]
    children = {}
    for ch, par in parent_of.items():
        if ch in cj and par in cj:
            children.setdefault(cj[par], []).append(cj[ch])
    cp, hi = args.call_precision, args.high

    rows, tie_rows, n_tie, n_changed, n_desc, n_weak = [], [], 0, 0, 0, 0
    prog = rp.Progress("final", n, "genes", every=60)
    for i, g in enumerate(genes):
        if i % 2000 == 0:
            prog.update(done=i)
        sym = symbol.get(g, "") or ""
        ann = str(card.at[g, "Gene_name"]) if card is not None and g in card.index and "Gene_name" in card.columns else ""
        kt = known_text(g) if studied[i] else ""
        status = ("transposon-related" if is_te[i] else
                  ("studied" if kt else "studied (no category matched)") if studied[i] else "not studied")
        row = {"MSU_ID": g, "Symbol": sym, "Annotation": ann, "Status": status, "Known_functions": kt}
        if is_te[i]:
            row.update(Best_guess="", Best_guess_category="", Best_guess_level="", Probability=np.nan,
                       Precision_in_testing=np.nan, Lift_vs_chance=np.nan, Confidence="Not predicted",
                       Runner_up="", Layer2="", Other_calls="", Main_data_type="", Evidence="", Model_test="",
                       Caution="transposon-related: not predicted")
            row["Abstract"] = (f"{sym + ' (' + g + ')' if sym else g} is transposon-related, so no function is "
                               "predicted for it.")
            rows.append(row)
            continue
        cand = [j for j in spec if not known[i, j] and np.isfinite(P1[i, j])]
        gcand = [j for j in gen if not known[i, j] and np.isfinite(P1[i, j])]
        pick, lean, runner, l2note, desc_from = None, None, None, "not needed", None

        def weak(j):      # very weak: below --weak-p, or below --weak-lift times chance
            return P1[i, j] < args.weak_p or (base[j] > 0 and P1[i, j] / base[j] < args.weak_lift)
        if cand:
            order = sorted(cand, key=lambda j: -P1[i, j])
            top = order[0]
            tied = [] if weak(top) else [j for j in order
                                         if P1[i, j] >= P1[i, top] - args.tie_margin and not weak(j)]
            pick = top
            if len(tied) > 1:
                n_tie += 1
                pick = max(tied, key=lambda j: (P2[i, j], P1[i, j]))
                changed = pick != top
                n_changed += changed
                l2note = "consulted: changed the order" if changed else "consulted: same order"
                tie_rows.append({"MSU_ID": g, "Symbol": sym,
                                 "Tied_categories": "; ".join(f"{path_of(cats[j], parent_of)} (layer 1 {P1[i, j]:.3f}, "
                                                              f"layer 2 {P2[i, j]:.3f})" for j in tied),
                                 "First_layer_pick": path_of(cats[top], parent_of),
                                 "Final_pick": path_of(cats[pick], parent_of), "Changed": "yes" if changed else "no"})
            while children.get(pick):
                kids = [k for k in children[pick] if not known[i, k] and np.isfinite(P1[i, k])]
                best = max(kids, key=lambda k: P1[i, k]) if kids else None
                if best is None or P1[i, best] < args.descend * P1[i, pick] or weak(best):
                    break
                desc_from = desc_from if desc_from is not None else pick
                pick = best
            if desc_from is not None:
                n_desc += 1
            rest = [j for j in order if j != pick and not related(j, pick)]   # another branch, not its own parent
            runner = rest[0] if rest else None
        level_word, conf = "specific", ""
        very_weak = pick is None or weak(pick)
        if very_weak:
            n_weak += 1
            lean = pick
            gbest = max(gcand, key=lambda j: P1[i, j]) if gcand else None
            if gbest is not None and not weak(gbest):      # rule 4: the general category, if it has signal
                pick, level_word, conf = gbest, "general (fallback)", "General only"
            else:                                          # not even the general category: say so
                level_word, conf = "specific (no clear signal)", "No clear signal"
        else:
            conf = "High" if P1[i, pick] >= hi else "Call" if P1[i, pick] >= cp else "Best guess"
        if pick is not None:
            p = P1[i, pick]
            lift = p / base[pick] if base[pick] > 0 else np.nan
        if pick is None:
            row.update(Best_guess="", Best_guess_category="", Best_guess_level="", Probability=np.nan,
                       Precision_in_testing=np.nan, Lift_vs_chance=np.nan, Confidence="No model", Runner_up="",
                       Layer2="", Other_calls="", Main_data_type="", Evidence="", Model_test="", Caution="",
                       Abstract=f"{sym + ' (' + g + ')' if sym else g}: no category could be scored.")
            rows.append(row)
            continue
        c = cats[pick]
        others = [j for j in spec if j != pick and not related(j, pick) and not known[i, j] and P1[i, j] >= cp]
        called_spec = set(others) | ({pick} if P1[i, pick] >= cp else set())
        gen_calls = [j for j in gen if j != pick and not known[i, j] and P1[i, j] >= cp     # a general call only
                     and not any(cats[j] in RE.ancestors(cats[k], parent_of) for k in called_spec)]  # if none below
        others = sorted(others, key=lambda j: -P1[i, j]) + sorted(gen_calls, key=lambda j: -P1[i, j])
        other_txt = "; ".join(f"{path_of(cats[j], parent_of)} ({P1[i, j]:.2f})" for j in others)
        mt = main_type.get((g, c), "") if P1[i, pick] >= cp else ""
        caution = []
        if mt == "tissue co-expression" and c in weak_tissue:
            caution.append("this call rests mainly on tissue co-expression, which did not clearly help in testing "
                           "for this category: treat it as a hypothesis")
        if level_word.startswith("general"):
            caution.append("no specific category stands out")
        elif conf == "No clear signal":
            caution.append("no clear signal in the data: this is the closest category, not a prediction")
        ev = ""
        if not args.no_evidence:
            ev = ev_fn(g, c) if ev_fn is not None else card_evidence(g)
            if ev:
                ev = "; ".join(ev.split("; ")[:args.evidence_items])
        mtst = model_test.get(c)
        mtxt = (f"AUROC {mtst[0]:.2f}, AUPRC {mtst[1]:.2f} (random {mtst[2]:.2f})" if mtst else "")
        if conf == "General only" and lean is not None:      # the specific lean, for the record
            runner = lean
        runner_txt = (f"{path_of(cats[runner], parent_of)} ({P1[i, runner]:.2f})"
                      if runner is not None and conf != "No clear signal" else "")
        row.update(Best_guess=path_of(c, parent_of), Best_guess_category=c, Best_guess_level=level_word,
                   Probability=round(float(p), 4), Precision_in_testing=round(float(PT[i, pick]), 4)
                   if np.isfinite(PT[i, pick]) else np.nan,
                   Lift_vs_chance=round(float(lift), 2) if np.isfinite(lift) else np.nan, Confidence=conf,
                   Runner_up=runner_txt, Layer2=l2note, Other_calls=other_txt, Main_data_type=mt, Evidence=ev,
                   Model_test=mtxt, Caution="; ".join(caution))

        # ---- the abstract
        name = f"{sym} ({g})" if sym else g
        s = [name + (f", annotated as '{ann}'," if ann and ann.lower() not in ("expressed protein", "nan") else "")
             + (f" is linked by papers to {kt}." if kt else " has no paper linking it to a function yet."
                if not studied[i] else " has papers, but none matched a function category.")]
        if level_word.startswith("general"):
            s.append(f"No specific function stands out: the best specific category, "
                     f"{path_of(cats[lean], parent_of) if lean is not None else 'none'}, reaches only "
                     f"{pct(P1[i, lean]) if lean is not None else '-'}"
                     + (f" ({P1[i, lean] / base[lean]:.1f} times chance)" if lean is not None and base[lean] > 0 else "")
                     + f", so the best guess stays general: {plain(c)} ({pct(p)}).")
        elif conf == "No clear signal":
            s.append(f"No clear signal: no category scores clearly above chance. The closest is "
                     f"{path_of(c, parent_of)} ({pct(p)}"
                     + (f", {lift:.1f} times chance" if np.isfinite(lift) else "") + ").")
        else:
            word = {"High": "a high-confidence call", "Call": "a confident call",
                    "Best guess": "below the call line, so treat it as a lead to test"}[conf]
            s.append(f"Best guess: {path_of(c, parent_of)}, with an estimated {pct(p)} chance of being right "
                     f"({word}; {lift:.1f} times chance).")
            if desc_from is not None:
                s.append(f"It names {plain(c)} rather than {plain(cats[desc_from])}, because the narrower category "
                         f"keeps most of the confidence ({pct(P1[i, desc_from])}).")
            if runner is not None and P1[i, runner] >= p - 0.1:
                s.append(f"A close second is {path_of(cats[runner], parent_of)} ({pct(P1[i, runner])}).")
            if l2note.startswith("consulted"):
                s.append("The first layer scored the top categories almost the same; layer 2 (the combo rules) "
                         + ("broke the tie in favour of this one." if "changed" in l2note else
                            "was consulted and kept the first layer's order."))
        if ev:
            s.append(f"Evidence: {ev}.")
        elif not args.no_evidence:
            s.append("No single strong lead in the data: the guess rests on weak, spread-out signals.")
        if mtxt:
            s.append(f"How well {plain(c)} is predicted in testing: {mtxt}.")
        if other_txt:
            s.append(f"Also called for: {other_txt}.")
        if caution:
            s.append("Caution: " + "; ".join(caution) + ".")
        row["Abstract"] = " ".join(s)
        rows.append(row)
    prog.update(done=n)

    table = pd.DataFrame(rows, columns=[c for c, _ in COLUMNS])
    for col in ("Known_functions", "Runner_up", "Other_calls", "Evidence", "Caution", "Abstract"):
        table[col] = table[col].map(no_any)
    rp.save_csv(table, fin / "final_predictions_all_genes.csv")
    log("final", f"best guesses: {n - int(is_te.sum()):,} genes; layer 2 consulted for {n_tie:,} near-ties, changed "
                 f"the order of {n_changed:,}; {n_desc:,} named a narrower category; {n_weak:,} very weak "
                 f"({int((table['Confidence'] == 'General only').sum()):,} general only, "
                 f"{int((table['Confidence'] == 'No clear signal').sum()):,} no clear signal)")
    rp.save_csv(pd.DataFrame(tie_rows, columns=["MSU_ID", "Symbol", "Tied_categories", "First_layer_pick", "Final_pick",
                                                "Changed"]), fin / "final_tiebreaks.csv")

    # ---- the final calls: the first layer's, in the columns of layer2_calls.csv
    if calls1 is not None and len(calls1):
        fc = calls1.copy()
        for col in CALL_COLUMNS:
            if col not in fc.columns:
                fc[col] = ""
        fc["Layer"] = "first layer"
        fc["First_layer_probability"] = fc["Probability"]
        fc["First_layer_call"] = "yes"
        fc = fc[CALL_COLUMNS].copy()
        fc["Category_path"] = [path_of(c, parent_of) for c in fc["Category"]]
        fc["Category_level"] = [level.get(c, "sub") for c in fc["Category"]]
        rp.save_csv(fc, fin / "final_calls.csv")
        log("final", f"final calls (the first layer's): {len(fc):,}")
    else:
        log("final", "WARNING no ensemble_calls.csv: final_calls.csv not written")

    # ---- summary and column guide
    summ = [{"What": "confidence", "Value": k, "Genes": int(v)} for k, v in table["Confidence"].value_counts().items()]
    bg = table[table["Best_guess"] != ""]
    summ += [{"What": "best guess (" + lvl + ")", "Value": k, "Genes": int(v)}
             for lvl in ("specific", "general (fallback)", "specific (no clear signal)")
             for k, v in bg[bg["Best_guess_level"] == lvl]["Best_guess"].value_counts().items()]
    summ += [{"What": "layer 2", "Value": k, "Genes": int(v)} for k, v in table["Layer2"].value_counts().items() if k]
    rp.save_csv(pd.DataFrame(summ), fin / "final_summary.csv")
    guide = pd.DataFrame(COLUMNS, columns=["Column", "Meaning"])
    guide.loc[guide["Column"] == "Best_guess_category", "Meaning"] += " (CSV only, for joining tables)"
    rules = pd.DataFrame([
        ("Rule 1", f"the first layer decides; a call is a probability >= {cp} (High >= {hi})"),
        ("Rule 2", f"layer 2 only breaks near-ties (top categories within {args.tie_margin} in probability)"),
        ("Rule 3", f"the best guess is specific; one step narrower when that keeps >= {args.descend:.0%} of the probability"),
        ("Rule 4", f"general only when the specific is very weak (probability < {args.weak_p} or < {args.weak_lift} x "
                   "chance) and the general one is not; otherwise 'No clear signal'"),
        ("Rule 5", "names general -> specific, without '(any)'"),
    ], columns=["Column", "Meaning"])
    rp.save_csv(pd.concat([guide, rules], ignore_index=True), fin / "final_columns.csv")
    if not args.no_excel:
        try:
            with pd.ExcelWriter(fin / "final_predictions_all_genes.xlsx", engine="openpyxl") as xw:
                table.drop(columns=["Best_guess_category"]).to_excel(xw, sheet_name="All genes", index=False)
                pd.concat([guide, rules], ignore_index=True).to_excel(xw, sheet_name="How to read", index=False)
                ws = xw.sheets["All genes"]
                ws.freeze_panes = "B2"
                widths = {"A": 16, "B": 12, "C": 30, "D": 22, "E": 34, "F": 34, "K": 18, "L": 30, "N": 34, "P": 80,
                          "Q": 30, "S": 120}
                for col, w in widths.items():
                    ws.column_dimensions[col].width = w
            log("final", f"-> {fin / 'final_predictions_all_genes.xlsx'}")
        except Exception as exc:
            log("final", f"WARNING the Excel file was not written ({exc}); the CSV has everything")
    calibration_check(rp, fin, S1, Y, studied, cats, level, args)
    top_candidates(rp, fin, table, calls1, parent_of, level, args)
    log("final", f"-> {fin}/ in {time.time() - t0:.0f} s")


def _wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def calibration_check(rp, fin, S1, Y, studied, cats, level, args):
    """Is a probability of 0.7 right 70% of the time? The probabilities are made by isotonic calibration on
    the studied genes' cross-validated scores, so checking them on the same genes would flatter them. Here the
    calibration itself is cross-fitted: for every category the studied genes are split in 5, the calibration
    is fitted on 4 parts and applied to the 5th, and the predicted probabilities are compared with what is
    known, in bins. -> final_calibration.csv"""
    from sklearn.isotonic import IsotonicRegression
    rng = np.random.default_rng(args.seed)
    P, O, L = [], [], []
    for j, c in enumerate(cats):
        idx = np.flatnonzero(studied & np.isfinite(S1[:, j]) & np.isfinite(Y[:, j]))
        if len(idx) < 50 or Y[idx, j].sum() < 5:
            continue
        fold = rng.permutation(len(idx)) % 5
        p = np.full(len(idx), np.nan)
        for k in range(5):
            tr, te = fold != k, fold == k
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(S1[idx[tr], j], Y[idx[tr], j])
            p[te] = iso.predict(S1[idx[te], j])
        P.append(p)
        O.append(Y[idx, j])
        L.append(np.full(len(idx), level.get(c, "sub")))
    if not P:
        rp.log("final", "calibration check: no category had enough studied genes")
        return
    P, O, L = np.concatenate(P), np.concatenate(O), np.concatenate(L)
    edges = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0000001]
    rows = []
    for subset, mask in (("all categories", np.ones(len(P), bool)), ("specific categories", L != "general"),
                         ("general categories", L == "general")):
        if not mask.any():
            continue
        pp, oo = P[mask], O[mask]
        n_all = len(pp)
        ece = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (pp >= lo) & (pp < hi)
            n = int(m.sum())
            if n == 0:
                continue
            k = float(oo[m].sum())
            cl, ch = _wilson(k, n)
            ece += n / n_all * abs(k / n - pp[m].mean())
            rows.append({"Subset": subset, "Row": "bin", "Bin_low": lo, "Bin_high": min(hi, 1.0), "Pairs": n,
                         "Mean_predicted": round(float(pp[m].mean()), 4), "Observed": round(k / n, 4),
                         "Observed_CI_low": round(cl, 4), "Observed_CI_high": round(ch, 4)})
        for thr in (args.call_precision, args.high):
            m = pp >= thr
            n = int(m.sum())
            k = float(oo[m].sum())
            cl, ch = _wilson(k, n)
            rows.append({"Subset": subset, "Row": f"probability >= {thr}", "Bin_low": thr, "Bin_high": 1.0,
                         "Pairs": n, "Mean_predicted": round(float(pp[m].mean()), 4) if n else np.nan,
                         "Observed": round(k / n, 4) if n else np.nan, "Observed_CI_low": round(cl, 4),
                         "Observed_CI_high": round(ch, 4)})
        base = oo.mean()
        rows.append({"Subset": subset, "Row": "summary", "Pairs": n_all,
                     "Mean_predicted": round(float(pp.mean()), 4), "Observed": round(float(base), 4),
                     "ECE": round(float(ece), 4), "Brier": round(float(np.mean((pp - oo) ** 2)), 5),
                     "Brier_of_share_known": round(float(np.mean((base - oo) ** 2)), 5)})
    rp.save_csv(pd.DataFrame(rows), fin / "final_calibration.csv")
    s = [r for r in rows if r["Row"] == "summary" and r["Subset"] == "all categories"][0]
    hi = [r for r in rows if r["Row"] == f"probability >= {args.high}" and r["Subset"] == "all categories"][0]
    rp.log("final", f"calibration check (cross-fitted): expected calibration error {s['ECE']:.3f}; of the studied "
                    f"gene-category pairs given >= {args.high}, {hi['Observed']:.0%} were truly known "
                    f"({hi['Pairs']:,} pairs)" if hi["Pairs"] else
           f"calibration check (cross-fitted): expected calibration error {s['ECE']:.3f}")


def _types_from_breakdown(text, min_share):
    """'promoter motifs 63%; GO slim + KEGG 13%' -> the data types at or above min_share percent"""
    out = []
    for part in str(text).split(";"):
        m = re.match(r"\s*(.+?)\s+([\d.]+)%\s*$", part)
        if m and float(m.group(2)) >= min_share:
            out.append(m.group(1))
    return out


def top_candidates(rp, fin, table, calls1, parent_of, level, args):
    """Per specific category, the strongest new predictions: High calls (probability >= --high), with the data
    types that carry at least --support-share % of the first layer's formula. 'Two independent data types'
    is your reliability rule. -> final_top_candidates.csv"""
    if calls1 is None or not len(calls1):
        return
    c = calls1.copy()
    c["P"] = pd.to_numeric(c["Probability"], errors="coerce")
    c = c[(c["P"] >= args.high) & (c["Category"].map(lambda x: level.get(x, "sub")) != "general")]
    if not len(c):
        rp.save_csv(pd.DataFrame(), fin / "final_top_candidates.csv")
        return
    sup = [_types_from_breakdown(t, args.support_share) for t in c.get("Formula_breakdown", [""] * len(c))]
    c["Supporting_data_types"] = ["; ".join(x) for x in sup]
    c["Two_independent_data_types"] = ["yes" if len(x) >= 2 else "no" for x in sup]
    c["Category_path"] = [path_of(x, parent_of) for x in c["Category"]]
    ab = table.set_index("MSU_ID")
    c["Annotation"] = [ab.at[g, "Annotation"] if g in ab.index else "" for g in c["MSU_ID"]]
    c["Evidence"] = [no_any(ab.at[g, "Evidence"]) if g in ab.index and ab.at[g, "Best_guess_category"] == k else ""
                     for g, k in zip(c["MSU_ID"], c["Category"])]
    c = c.sort_values(["Category_path", "Two_independent_data_types", "P"], ascending=[True, False, False])
    c = c.groupby("Category", sort=False).head(args.top_n)
    cols = ["Category_path", "MSU_ID", "Symbol", "Annotation", "Probability", "Precision_in_testing",
            "Models_agreeing", "Main_data_type", "Supporting_data_types", "Two_independent_data_types", "Evidence"]
    out = c[[x for x in cols if x in c.columns]]
    rp.save_csv(out, fin / "final_top_candidates.csv")
    rp.log("final", f"top candidates: {len(out):,} High calls in {out['Category_path'].nunique()} specific categories "
                    f"({int((out['Two_independent_data_types'] == 'yes').sum()):,} backed by two data types)")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--pipeline", default=str(HERE / "rice_pipeline.py"))
    own.add_argument("--tie-margin", type=float, default=0.05)
    own.add_argument("--descend", type=float, default=0.8)
    own.add_argument("--weak-p", type=float, default=0.05)
    own.add_argument("--weak-lift", type=float, default=2.0)
    own.add_argument("--high", type=float, default=0.7)
    own.add_argument("--tissue-min-share", type=float, default=1.0)
    own.add_argument("--evidence-items", type=int, default=4)
    own.add_argument("--support-share", type=float, default=15.0)
    own.add_argument("--top-n", type=int, default=10)
    own.add_argument("--no-evidence", action="store_true")
    own.add_argument("--no-excel", action="store_true")
    own.add_argument("--no-hierarchy", action="store_true")
    own.add_argument("-h", "--help", action="store_true")
    mine, rest = own.parse_known_args(argv)
    if mine.help:
        print(__doc__)
        print("options of this script:\n"
              "  --tie-margin X      near-tie: top categories within X in probability (default 0.05)\n"
              "  --descend X         name a narrower category if it keeps X of the probability (default 0.8)\n"
              "  --weak-p X          very weak below this probability (default 0.05) ...\n"
              "  --weak-lift X       ... or below X times chance (default 2)\n"
              "  --high X            High confidence from this probability (default 0.7)\n"
              "  --tissue-min-share X  caution when a call rests on tissue co-expression whose learning share\n"
              "                      for the category is at most X % (default 1)\n"
              "  --evidence-items N  evidence facts per gene (default 4)\n"
              "  --support-share X   a data type supports a call from X % of the formula (default 15)\n"
              "  --top-n N           top candidates per specific category (default 10)\n"
              "  --no-evidence       skip the evidence (quick; no need to load the inputs)\n"
              "  --no-excel          CSV only\n"
              "  --no-hierarchy      labels as they are (only if rice_ensemble.py also ran with it)\n"
              "  --pipeline PATH     rice_pipeline.py to use (default: next to this script)\n"
              "and any option of rice_pipeline.py: --out-dir, --categories, --call-precision ...")
        return 0
    pipe = Path(mine.pipeline)
    if not pipe.exists() and Path("rice_pipeline.py").exists():
        pipe = Path("rice_pipeline.py")
    rp = RE.load_pipeline(pipe)
    parser = rp.build_parser()
    args = parser.parse_args(["function"] + rest)
    rp.resolve_paths(args, parser)
    for k, v in vars(mine).items():
        if k not in ("pipeline", "help"):
            setattr(args, k, v)
    rp.MONITOR.out_dir = None          # leave the pipeline's run status alone
    print(f"rice_final {__version__} with rice_pipeline {getattr(rp, '__version__', '?')}", flush=True)
    try:
        run(rp, args)
    except (rp.MissingDependency, rp.PipelineError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
