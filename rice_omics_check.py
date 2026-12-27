#!/usr/bin/env python3
"""
rice_omics_check.py - the known genes re-examined: do the omics data agree with the papers? (2026-11-25)

THE QUESTION
  Papers link a gene to a function (say drought). Do the gene's own data say the same? The data do not know
  category names: a category's pattern is learned from the OTHER genes the papers put in it. So each
  verdict compares one gene with its literature peers: does it behave like the other drought genes?

HOW
  The pipeline's own function model (the same classifier as the function step) is trained again with only one
  group of data types at a time, a 'witness', in 5-fold cross-validation over the studied genes:
    omics witness     co-expression, tissue co-expression, STRING links, promoter motifs, known TF binding sites
    sequence witness  protein domains, BLAST relatives, protein embedding, OGR DNA embedding,
                      gene/protein structure
    left out          GO slim + KEGG and chromosome region: they carry existing annotation, so with them the
                      papers would partly agree with themselves
  Every studied gene is scored, for every category, by a model trained without its own label (its fold was
  held out, and its label is hidden from the guilt-by-association counts too). The held-out scores become
  probabilities by isotonic calibration. A gene known for a category is also known for every category above
  it (drought -> abiotic stress), as in the first layer.

VERDICTS (per studied gene and category; only where the witness tests well: AUROC >= --min-auroc, 0.65)
  lift = probability / share of studied genes known for the category (1 = chance)
  agree       the papers say it and the witness gives lift >= --agree-lift (2)
  conflict    the papers say it and the witness gives lift < 1 (below chance)
  weak        the papers say it, in between
  extra       the papers do not say it and the witness gives probability >= --extra-p (0.5): a possible second
              function, or a trait nobody tested
  no verdict  the witness does not test well for this category (a blurred pattern gives no verdict)
  The two witnesses are combined: agree (both), agree (omics only), agree (sequence only), conflict (both),
  conflict (omics only), conflict (sequence only), witnesses disagree, weak.

READING A CONFLICT
  A conflict means: this gene does not behave like the other genes the papers put in the category. Possible
  reasons, and only one of them is 'the paper is wrong': the label is ours and wrong (keyword rule or the
  language model misread the paper: see Label_source), the condition is missing from the expression data,
  the phenotype was seen only on overexpression, the control is at protein level (e.g. phosphorylation,
  invisible to expression), or the category's model is weak. --evidence-types asks the local language model
  which kind of evidence each conflict gene's papers give.

OUTPUTS (output/omics_check/)
  witness_performance.csv     per category and witness: genes, known genes, AUROC, AUPRC, AUPRC / random
  known_gene_verdicts.csv     per known gene and literature category: both witnesses' probability, lift and
                              verdict, the combined verdict, where the label came from
  extra_functions.csv         studied genes x categories the papers do not mention, probability >= --extra-p
  extra_function_map.csv      literature category -> suggested category: genes (one witness, both witnesses)
  tradeoff.csv                the extra functions between --tradeoff A and B (default biotic stress and seed,
                              grain and yield): growth-defence trade-off candidates, both directions
  positive_controls.csv       the genes named in --controls (IPA1/OsSPL14/WFP, Pigm ...): all their rows
  omics_check_summary.csv     per category: verdict counts per witness and combined, extra functions
  conflict_evidence_types.csv (with --evidence-types) the kind of evidence in each conflict gene's papers

    cd ~/rice_pipeline
    python rice_omics_check.py                    # after the pipeline; about two cross-validations of the
                                                  # function step (one per witness)
    python rice_omics_check.py --evidence-types   # also ask Ollama about the conflicts' papers
"""
import argparse
import hashlib
import json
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
ARROW = " → "
WITNESSES = {
    "omics": ["co-expression", "tissue co-expression", "STRING links", "promoter motifs", "known TF binding sites"],
    "sequence": ["protein domains", "BLAST relatives", "protein embedding", "OGR DNA embedding",
                 "gene/protein structure"],
}
LEFT_OUT = ["GO slim + KEGG", "chromosome region"]
EVIDENCE_TYPES = ["loss-of-function mutant (natural, T-DNA, Tos17, CRISPR or other knock-out)",
                  "knock-down (RNAi, antisense, artificial microRNA)",
                  "overexpression",
                  "natural variation (QTL cloning, association, allele comparison)",
                  "complementation or rescue",
                  "expression only (no genetic test)",
                  "biochemistry or interaction only"]


def plain(c) -> str:
    c = str(c)
    return c[:-6].rstrip() if c.endswith("(any)") else c


_PATHS = {}


def path_of(c, parent_of) -> str:
    """general -> ... -> specific, without '(any)'"""
    if c not in _PATHS:
        _PATHS[c] = ARROW.join(plain(x) for x in reversed([c] + RE.ancestors(c, parent_of)))
    return _PATHS[c]


def verdict(known, p, lift, ok, agree_lift, extra_p) -> str:
    if not ok or not np.isfinite(p):
        return "no verdict"
    if known:
        return "agree" if lift >= agree_lift else "conflict" if lift < 1 else "weak"
    return "extra" if p >= extra_p else ""


def combine(vo, vs) -> str:
    if vo == vs == "no verdict":
        return "no verdict"
    if vo == "agree" and vs == "agree":
        return "agree (both)"
    if vo == "conflict" and vs == "conflict":
        return "conflict (both)"
    if {vo, vs} == {"agree", "conflict"}:
        return "witnesses disagree"
    if vo == "agree":
        return "agree (omics only)"
    if vs == "agree":
        return "agree (sequence only)"
    if vo == "conflict":
        return "conflict (omics only)"
    if vs == "conflict":
        return "conflict (sequence only)"
    return "weak"


# ------------------------------------------------------------------ the witnesses -------------------
def run(rp, args):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    log = rp.log
    t0 = time.time()
    out, flat, _, modelled, inp, sources = rp._function_setup(args, step="omics_check")
    oc = out / "omics_check"
    oc.mkdir(parents=True, exist_ok=True)
    parent_of = {} if args.no_hierarchy else RE.read_hierarchy(args.categories)
    labels = flat.copy()
    if parent_of:
        RE.apply_hierarchy(labels, parent_of)
    have = {label: (st, gl) for label, st, gl in sources}
    wit = {}
    for w, names in WITNESSES.items():
        used = [x for x in names if x in have]
        missing = [x for x in names if x not in have]
        if not used:
            log("omics_check", f"WARNING the {w} witness has none of its data types; it is skipped")
            continue
        wit[w] = ([b for x in used for b in have[x][0]], [g for x in used for g in have[x][1]])
        log("omics_check", f"{w} witness: {', '.join(used)}" + (f" (not available: {', '.join(missing)})" if missing else ""))
    if not wit:
        raise rp.MissingDependency("neither witness has any of its data types")
    log("omics_check", "left out (they carry existing annotation): " + ", ".join(x for x in LEFT_OUT if x in have))

    lab = labels[labels["MSU_ID"].isin(inp.index)].drop_duplicates("MSU_ID").reset_index(drop=True)
    li = lab["MSU_ID"].map(inp.index).to_numpy(dtype=int)
    flab = flat[flat["MSU_ID"].isin(inp.index)].drop_duplicates("MSU_ID").set_index("MSU_ID")
    symbols = {g: str(s).split(";")[0].strip() for g, s in zip(lab["MSU_ID"], lab.get("Symbols", ""))}
    cats = [c for c in modelled if c in lab.columns]
    prog = rp.Progress("omics_check", len(cats) * args.cv_folds * len(wit), "models fitted")
    fitted = 0
    perf, P, Y, OK, BASE = [], {}, {}, {}, {}
    for c in cats:
        y = np.full(inp.n, np.nan)
        y[li] = (pd.to_numeric(lab[c], errors="coerce").fillna(0).to_numpy() > 0).astype(float)
        known_idx = np.flatnonzero(~np.isnan(y))
        n_pos = int(np.nansum(y))
        folds = min(args.cv_folds, n_pos, len(known_idx) - n_pos)
        if folds < 2:
            log("omics_check", f"{c}: too few genes on one side to test; skipped")
            continue
        oof = {w: np.full(inp.n, np.nan) for w in wit}
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.seed)
        for tr, te_ in skf.split(known_idx, y[known_idx]):
            tr_i, te_i = known_idx[tr], known_idx[te_]
            y_vis = y.copy()
            y_vis[te_i] = np.nan               # the test genes' labels are hidden, as in the function step
            lf = rp.label_features(inp, y_vis)
            for w, (blocks, groups) in wit.items():
                model = rp._fit_classifier(rp._design(inp, lf, blocks, groups, tr_i), y[tr_i], args)
                oof[w][te_i] = model.predict_proba(rp._design(inp, lf, blocks, groups, te_i))[:, 1]
                fitted += 1
                prog.update(done=fitted)
        yk, base = y[known_idx], float(np.mean(y[known_idx]))
        BASE[c], Y[c] = base, y
        for w in wit:
            s = oof[w][known_idx]
            auroc = float(roc_auc_score(yk, s)) if 0 < yk.sum() < len(yk) else np.nan
            ap = float(average_precision_score(yk, s)) if yk.sum() > 0 else np.nan
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s, yk)
            p = np.full(inp.n, np.nan)
            p[known_idx] = iso.predict(s)
            P[(c, w)] = p
            OK[(c, w)] = bool(np.isfinite(auroc) and auroc >= args.min_auroc)
            perf.append({"Category": c, "Category_path": path_of(c, parent_of), "Witness": w,
                         "Genes_tested": int(len(known_idx)), "Known_genes": int(yk.sum()),
                         "Share_known": round(base, 4), "AUROC": round(auroc, 4), "AUPRC": round(ap, 4),
                         "AUPRC_vs_random": round(ap / base, 2) if base > 0 else np.nan,
                         "Gives_verdicts": "yes" if OK[(c, w)] else f"no (AUROC < {args.min_auroc})"})
    prog.update(done=fitted)
    if not perf:
        raise rp.PipelineError("no category could be tested")
    rp.save_csv(pd.DataFrame(perf), oc / "witness_performance.csv")
    log("omics_check", f"{len({r['Category'] for r in perf})} categories tested with {len(wit)} witness(es); "
                       f"{sum(r['Gives_verdicts'] == 'yes' for r in perf)} category-witness pairs test well enough "
                       f"for verdicts (AUROC >= {args.min_auroc})")

    # ---- where each label came from (keyword rules, language model, both, or a category below)
    src = {}
    agree_p = out / "label_agreement_genes.csv"
    la = rp._read_out(agree_p)
    if la is not None and len(la):
        src = {(g, c): f for g, c, f in zip(la["MSU_ID"], la["Category"], la["Found_by"])}

    def own_cats(g):
        if g not in flab.index:
            return []
        cs = [x.strip() for x in str(flab.at[g, "Categories"]).split(";") if x.strip()] \
            if "Categories" in flab.columns else []
        return [x for x in cs if not any(x in RE.ancestors(o, parent_of) for o in cs)]

    # ---- verdicts
    tested = sorted(Y)
    rows, extra = [], []
    gene_ids = inp.genes
    for c in tested:
        y = Y[c]
        studied = np.flatnonzero(~np.isnan(y))
        po = P.get((c, "omics"), np.full(inp.n, np.nan))
        ps = P.get((c, "sequence"), np.full(inp.n, np.nan))
        ok_o, ok_s = OK.get((c, "omics"), False), OK.get((c, "sequence"), False)
        base = BASE[c]
        for i in studied:
            g = gene_ids[i]
            lo = po[i] / base if base > 0 and np.isfinite(po[i]) else np.nan
            ls = ps[i] / base if base > 0 and np.isfinite(ps[i]) else np.nan
            kn = y[i] == 1
            vo = verdict(kn, po[i], lo, ok_o, args.agree_lift, args.extra_p)
            vs = verdict(kn, ps[i], ls, ok_s, args.agree_lift, args.extra_p)
            if kn:
                flat_has = g in flab.index and c in flab.columns and str(flab.at[g, c]) not in ("", "0")
                rows.append({"MSU_ID": g, "Symbol": symbols.get(g, ""), "Category": c,
                             "Category_path": path_of(c, parent_of),
                             "Label_source": src.get((g, c), "") if flat_has else "a category below it",
                             "Omics_probability": round(float(po[i]), 4) if np.isfinite(po[i]) else np.nan,
                             "Omics_lift": round(float(lo), 2) if np.isfinite(lo) else np.nan, "Omics_verdict": vo,
                             "Sequence_probability": round(float(ps[i]), 4) if np.isfinite(ps[i]) else np.nan,
                             "Sequence_lift": round(float(ls), 2) if np.isfinite(ls) else np.nan,
                             "Sequence_verdict": vs, "Combined": combine(vo, vs)})
            elif vo == "extra" or vs == "extra":
                lit = own_cats(g)
                extra.append({"MSU_ID": g, "Symbol": symbols.get(g, ""), "Suggested_category": c,
                              "Suggested_path": path_of(c, parent_of),
                              "Known_for": "; ".join(path_of(x, parent_of) for x in lit),
                              "Known_categories": "; ".join(lit),
                              "Omics_probability": round(float(po[i]), 4) if np.isfinite(po[i]) else np.nan,
                              "Sequence_probability": round(float(ps[i]), 4) if np.isfinite(ps[i]) else np.nan,
                              "Witnesses": ("both" if vo == vs == "extra" else "omics" if vo == "extra" else "sequence")})
    kv = pd.DataFrame(rows)
    ex = pd.DataFrame(extra, columns=["MSU_ID", "Symbol", "Suggested_category", "Suggested_path", "Known_for",
                                      "Known_categories", "Omics_probability", "Sequence_probability", "Witnesses"])
    # a gene's extra function in a category ABOVE one of its own is not extra (hierarchy) - already excluded,
    # because the hierarchy made it known there; one BELOW one of its own is a narrowing, kept but marked
    if len(ex):
        ex["Relation"] = ["narrower than a known category" if any(c2 in RE.ancestors(s, parent_of)
                                                                 for c2 in kc.split("; ") if c2) else ""
                          for s, kc in zip(ex["Suggested_category"], ex["Known_categories"])]
    rp.save_csv(kv, oc / "known_gene_verdicts.csv")
    rp.save_csv(ex, oc / "extra_functions.csv")

    # ---- extra-function map: literature category -> suggested category
    mp = []
    if len(ex):
        e2 = ex[ex["Relation"] == ""].copy()
        e2["Lit"] = e2["Known_categories"].str.split("; ")
        e2 = e2.explode("Lit")
        e2 = e2[e2["Lit"].astype(str) != ""]
        for (a, b), grp in e2.groupby(["Lit", "Suggested_category"]):
            mp.append({"Literature_category": a, "Literature_path": path_of(a, parent_of), "Suggested_category": b,
                       "Suggested_path": path_of(b, parent_of), "Genes_one_or_both_witnesses": int(grp["MSU_ID"].nunique()),
                       "Genes_both_witnesses": int(grp[grp["Witnesses"] == "both"]["MSU_ID"].nunique()),
                       "Examples": "; ".join((grp["Symbol"].where(grp["Symbol"] != "", grp["MSU_ID"])).head(5))})
    mp = pd.DataFrame(mp, columns=["Literature_category", "Literature_path", "Suggested_category", "Suggested_path",
                                   "Genes_one_or_both_witnesses", "Genes_both_witnesses", "Examples"])
    rp.save_csv(mp.sort_values("Genes_one_or_both_witnesses", ascending=False) if len(mp) else mp,
                oc / "extra_function_map.csv")

    # ---- growth-defence trade-off
    A, B = [x.strip() for x in args.tradeoff.split("|")] if "|" in args.tradeoff else (args.tradeoff, "")
    in_a = lambda c: c == A or A in RE.ancestors(c, parent_of)
    in_b = lambda c: c == B or B in RE.ancestors(c, parent_of)
    tr_rows = []
    if len(ex) and A and B:
        for r in ex.itertuples():
            ks = [k for k in r.Known_categories.split("; ") if k]
            if any(in_a(k) for k in ks) and in_b(r.Suggested_category):
                tr_rows.append({**r._asdict(), "Direction": f"{plain(A)} gene -> {plain(B)}"})
            elif any(in_b(k) for k in ks) and in_a(r.Suggested_category):
                tr_rows.append({**r._asdict(), "Direction": f"{plain(B)} gene -> {plain(A)}"})
    trd = pd.DataFrame(tr_rows, columns=["Index"] + list(ex.columns) + ["Direction"])
    trd = trd.drop(columns=["Index"], errors="ignore")
    rp.save_csv(trd, oc / "tradeoff.csv")
    if A and B:
        log("omics_check", f"trade-off {plain(A)} <-> {plain(B)}: {len(trd)} extra-function rows"
                           + ("" if any(in_a(c) for c in tested) and any(in_b(c) for c in tested)
                              else " (one side has no tested category: check --tradeoff names)"))

    # ---- positive controls
    want = {x.strip().lower() for x in args.controls.split(",") if x.strip()}
    sym_all = {g: [t.strip() for t in str(s).split(";") if t.strip()]
               for g, s in zip(lab["MSU_ID"], lab.get("Symbols", ""))}
    ctrl_genes = {g for g, ss in sym_all.items() if {t.lower() for t in ss} & want}
    pc = []
    for g in sorted(ctrl_genes):
        names = ", ".join(t for t in sym_all[g] if t.lower() in want)
        for r in kv[kv["MSU_ID"] == g].to_dict("records") if len(kv) else []:
            pc.append({"Control": names, "Row": "known function", **r})
        for r in ex[ex["MSU_ID"] == g].to_dict("records") if len(ex) else []:
            pc.append({"Control": names, "Row": "extra function", **r})
    if not ctrl_genes:
        pc.append({"Control": args.controls, "Row": "none of these symbols is among the studied genes"})
    rp.save_csv(pd.DataFrame(pc), oc / "positive_controls.csv")
    log("omics_check", f"positive controls: {len(ctrl_genes)} gene(s) found for {args.controls}")

    # ---- summary
    summ = []
    for c in tested:
        d = kv[kv["Category"] == c] if len(kv) else kv
        e = ex[ex["Suggested_category"] == c] if len(ex) else ex
        row = {"Category": c, "Category_path": path_of(c, parent_of), "Known_genes": int(len(d))}
        for w, col in (("Omics", "Omics_verdict"), ("Sequence", "Sequence_verdict")):
            for v in ("agree", "weak", "conflict", "no verdict"):
                row[f"{w}_{v.replace(' ', '_')}"] = int((d[col] == v).sum()) if len(d) else 0
        for v in ("agree (both)", "agree (omics only)", "agree (sequence only)", "conflict (both)",
                  "conflict (omics only)", "conflict (sequence only)", "witnesses disagree", "weak", "no verdict"):
            row["Combined_" + re.sub(r"\W+", "_", v).strip("_")] = int((d["Combined"] == v).sum()) if len(d) else 0
        row["Extra_one_witness"] = int(len(e))
        row["Extra_both_witnesses"] = int((e["Witnesses"] == "both").sum()) if len(e) else 0
        summ.append(row)
    rp.save_csv(pd.DataFrame(summ), oc / "omics_check_summary.csv")
    if len(kv):
        vc = kv["Combined"].value_counts()
        log("omics_check", "known gene-category pairs: " + ", ".join(f"{k} {v:,}" for k, v in vc.items()))
    log("omics_check", f"extra functions: {len(ex):,} gene-category pairs "
                       f"({int((ex['Witnesses'] == 'both').sum()) if len(ex) else 0:,} in both witnesses)")

    if args.evidence_types and len(kv):
        evidence_types(rp, args, out, oc, kv, parent_of)
    log("omics_check", f"-> {oc}/ in {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------------ what kind of evidence -----------
def evidence_types(rp, args, out, oc, kv, parent_of):
    """The local language model reads each conflict gene's papers (titles and abstracts) and says which kind
    of evidence they give for the category; each answer must quote the papers. Cached and resumable."""
    import requests
    log = rp.log
    papers = rp._read_out(out / "gene_papers.csv")
    if papers is None or not len(papers):
        log("omics_check", "WARNING no gene_papers.csv: no evidence types")
        return
    conf = kv[kv["Combined"].str.startswith("conflict")].copy()
    conf = conf.sort_values(["Combined", "Omics_lift"]).head(args.evidence_max)
    try:
        session, base, model = rp._ollama_session(args)
    except rp.MissingDependency as exc:
        log("omics_check", f"WARNING no evidence types: {exc}")
        return
    by_gene = {g: grp for g, grp in papers.groupby("MSU_ID")}
    cache_p = Path(args.features_dir) / "llm_evidence_types.jsonl"
    cache = {}
    if cache_p.exists():
        for line in cache_p.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                cache[rec["key"]] = rec["answer"]
            except (ValueError, KeyError):
                continue
    rules = ("You read papers about ONE rice gene. Say which kinds of evidence these papers give that the gene is "
             "involved in the function named below. Choose only from this list, copying the names exactly:\n- "
             + "\n- ".join(EVIDENCE_TYPES) + "\nFor each kind you choose, copy a few words from the text that show "
             "it, exactly as written. Choose none if the text does not test this function.\n"
             'Reply as JSON only: {"evidence": [{"kind": "...", "quote": "..."}]}\n\n')
    rows = []
    prog = rp.Progress("omics_check", len(conf), "conflicts read")
    with open(cache_p, "a", encoding="utf-8") as fh:
        for k, r in enumerate(conf.itertuples()):
            prog.update(done=k)
            grp = by_gene.get(r.MSU_ID)
            if grp is None:
                rows.append({"MSU_ID": r.MSU_ID, "Symbol": r.Symbol, "Category_path": r.Category_path,
                             "Combined": r.Combined, "Evidence_kinds": "", "Quotes": "", "Check": "no papers"})
                continue
            text = "\n\n".join(f"Title: {t} ({y})\nAbstract: {str(a)[:1200]}" for t, y, a in
                               list(zip(grp["Paper_title"], grp["Year"], grp["Abstract"]))[:4])
            prompt = rules + f"Gene: {r.Symbol or r.MSU_ID}\nFunction: {r.Category_path}\n\n{text}"
            key = hashlib.sha1((model + "\n" + prompt).encode()).hexdigest()
            if key not in cache:
                try:
                    resp = session.post(f"{base}/api/generate", timeout=(10, 600), json={
                        "model": model, "prompt": prompt, "stream": False, "format": "json",
                        "options": {"temperature": 0, "num_predict": 300, "num_ctx": 8192}})
                    resp.raise_for_status()
                    cache[key] = str(resp.json().get("response", ""))
                except (requests.RequestException, ValueError) as exc:
                    log("omics_check", f"WARNING Ollama stopped answering ({type(exc).__name__}); run again to continue")
                    break
                fh.write(json.dumps({"key": key, "gene": r.MSU_ID, "answer": cache[key]}) + "\n")
                fh.flush()
            try:
                ans = json.loads(cache[key]).get("evidence", []) or []
            except (ValueError, AttributeError):
                ans = []
            low = re.sub(r"\s+", " ", text.lower())
            kinds, quotes, bad = [], [], 0
            for a in ans if isinstance(ans, list) else []:
                kind, quote = str(a.get("kind", "")).strip(), str(a.get("quote", "")).strip()
                if kind not in EVIDENCE_TYPES:
                    bad += 1
                    continue
                if quote and re.sub(r"\s+", " ", quote.lower()) in low:
                    kinds.append(kind.split(" (")[0])
                    quotes.append(quote)
                else:
                    bad += 1
            rows.append({"MSU_ID": r.MSU_ID, "Symbol": r.Symbol, "Category_path": r.Category_path,
                         "Combined": r.Combined, "Evidence_kinds": "; ".join(dict.fromkeys(kinds)),
                         "Quotes": " | ".join(quotes),
                         "Check": "quotes found in the papers" if kinds and not bad else
                                  f"{bad} answer(s) without a matching quote dropped" if bad else "no kind given"})
    prog.update(done=len(conf))
    try:
        rp._ollama_unload(session, base, model)
    except Exception:
        pass
    rp.save_csv(pd.DataFrame(rows), oc / "conflict_evidence_types.csv")
    log("omics_check", f"evidence types for {len(rows)} conflicts -> conflict_evidence_types.csv")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--pipeline", default=str(HERE / "rice_pipeline.py"))
    own.add_argument("--min-auroc", type=float, default=0.65)
    own.add_argument("--agree-lift", type=float, default=2.0)
    own.add_argument("--extra-p", type=float, default=0.5)
    own.add_argument("--controls", default="IPA1,OsSPL14,WFP,Pigm,PigmR,PigmS")
    own.add_argument("--tradeoff", default="biotic stress (any)|seed, grain and yield (any)")
    own.add_argument("--evidence-types", action="store_true")
    own.add_argument("--evidence-max", type=int, default=400)
    own.add_argument("--no-hierarchy", action="store_true")
    own.add_argument("-h", "--help", action="store_true")
    mine, rest = own.parse_known_args(argv)
    if mine.help:
        print(__doc__)
        print("options of this script:\n"
              "  --min-auroc X       verdicts only where the witness tests at AUROC >= X (default 0.65)\n"
              "  --agree-lift X      agree from X times chance (default 2)\n"
              "  --extra-p X         extra function from probability X (default 0.5)\n"
              "  --controls A,B,...  symbols of the positive controls (default IPA1,OsSPL14,WFP,Pigm,PigmR,PigmS)\n"
              "  --tradeoff 'A|B'    the two categories of the trade-off table (default biotic stress (any)|seed,\n"
              "                      grain and yield (any))\n"
              "  --evidence-types    ask the local language model which kind of evidence the conflicts' papers give\n"
              "  --evidence-max N    at most N conflicts read (default 400)\n"
              "  --no-hierarchy      labels as they are\n"
              "  --pipeline PATH     rice_pipeline.py to use (default: next to this script)\n"
              "and any option of rice_pipeline.py: --out-dir, --categories, --cv-folds, --seed, --llm-model ...")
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
    rp.MONITOR.out_dir = None
    print(f"rice_omics_check {__version__} with rice_pipeline {getattr(rp, '__version__', '?')}", flush=True)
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
