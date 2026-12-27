#!/usr/bin/env python3
"""
rice_examples_excel.py - example genes for every function category as an Excel workbook, each with a
full explanation: why a known gene is known and how well the model recognised it; why a new gene is
predicted, how sure the model is, which models and which data types support it, and the evidence.

Reads the pipeline's, the ensemble's and the final step's output files only (changes nothing). The calls
are the final ones: output/final/final_calls.csv (the first layer decides; layer 2 only breaks ties; with the
abstract of every example gene) when it exists, else output/layer2/, else output/ensemble/, else the pipeline's. From ~/rice_pipeline:

    python rice_examples_excel.py              # -> output/figures/example_genes.xlsx

The genes are the same as in the R figure FigD8 when output/figures/figure_examples.csv exists
(run Rscript rice_figures.R first); otherwise they are picked here at random (--seed, --per-kind).
Needs pandas and openpyxl (pip install openpyxl).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "2026-11-25"
MAX_CELL = 32000


def read(path: Path):
    if not path.exists():
        return None
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def read_groups(path: Path) -> dict:
    """category -> group from the categories file's 'group' column ({} for a file without one), in its order"""
    out, head = {}, None
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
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


def read_parents(path: Path) -> dict:
    """child -> parent from the categories file's 'parent' column ({} without one)"""
    out, head = {}, None
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [x.strip() for x in line.split("\t")]
        if head is None:
            if parts[0].lower() == "category" and len(parts) > 1 and parts[1].lower() == "pattern":
                head = [x.lower() for x in parts]
                continue
            return out
        if "parent" in head:
            i = head.index("parent")
            if len(parts) > i and parts[i] and parts[i] != parts[0]:
                out[parts[0]] = parts[i]
    return out


_ANY = re.compile(r"\s*\(any\)")


def shown(df: pd.DataFrame, parent_of: dict) -> pd.DataFrame:
    """what the reader sees (2026-11-25): categories as general -> specific, never '(any)'"""
    def path(c):
        chain, p = [c], parent_of.get(c)
        while p and p not in chain:
            chain.append(p)
            p = parent_of.get(p)
        return " \u2192 ".join(_ANY.sub("", x) for x in reversed(chain))
    df = df.copy()
    if "Category" in df.columns:
        df["Category"] = df["Category"].map(lambda c: path(c) if isinstance(c, str) and c else c)
    for col in df.columns:
        df[col] = df[col].map(lambda v: _ANY.sub("", v) if isinstance(v, str) else v)
    return df


def num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def clean(x) -> str:
    s = "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x).strip()
    return "" if s.lower() in ("nan", "none") else s


def first_symbol(s: str) -> str:
    s = clean(s)
    return s.split(";")[0].strip() if s else ""


def sentence(*parts) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


def isotonic_prob(scores: np.ndarray, labels: np.ndarray):
    """Probability that a studied gene with this cross-validated score is a known example
    (isotonic regression), the ensemble's local calibration."""
    from sklearn.isotonic import IsotonicRegression
    ok = ~np.isnan(scores) & ~np.isnan(labels)
    if ok.sum() < 10 or labels[ok].sum() == 0:
        return None
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores[ok], labels[ok])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--per-kind", type=int, default=2, help="learned and predicted genes per category (when picked here)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--xlsx", default=None, help="output file (default: OUT/figures/example_genes.xlsx)")
    ap.add_argument("--categories", default="data/function_categories.tsv",
                    help="the categories file: its 'group' column is added to both sheets")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    if not out.is_dir():
        sys.exit(f"ERROR: no folder {out} here - run this from ~/rice_pipeline")
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        sys.exit("ERROR: openpyxl is missing:  pip install openpyxl")
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    xlsx = Path(args.xlsx) if args.xlsx else fig / "example_genes.xlsx"

    labels = read(out / "function_labels.csv")
    if labels is None:
        sys.exit(f"ERROR: {out / 'function_labels.csv'} missing (run the pipeline's labels step)")
    master = read(out / "rice_gene_master_table.csv")
    table = read(out / "gene_function_table.csv")
    lag = read(out / "label_agreement_genes.csv")
    ens_calls = read(out / "ensemble" / "ensemble_calls.csv")
    ens_pred = read(out / "ensemble" / "ensemble_predictions.csv")
    ens_val = read(out / "ensemble" / "ensemble_validation.csv")
    ens_sum = read(out / "ensemble" / "ensemble_summary.csv")
    use_ens = ens_calls is not None and ens_pred is not None
    l2_calls = read(out / "layer2" / "layer2_calls.csv")
    l2_pred = read(out / "layer2" / "layer2_predictions.csv")
    l2_sum = read(out / "layer2" / "layer2_summary.csv")
    use_l2 = use_ens and l2_calls is not None and l2_pred is not None
    fin_calls = read(out / "final" / "final_calls.csv")             # 2026-11-25: the first layer decides,
    fin_all = read(out / "final" / "final_predictions_all_genes.csv")   # layer 2 only breaks ties
    use_fin = use_ens and fin_calls is not None
    hier = read(out / "ensemble" / "ensemble_hierarchy.csv")
    if use_ens and hier is not None:     # as the ensemble: a gene known for a category is known for the one above
        for _, h in hier.iterrows():
            below = [c for c in str(h.get("Categories_below", "")).split("; ") if c in labels.columns]
            if h["Category"] in labels.columns and below:
                known = labels[below].eq("1").any(axis=1)
                labels.loc[known, h["Category"]] = "1"
    if use_fin:
        calls, scores, source = fin_calls, ens_pred, "final (first layer; layer 2 only breaks ties)"
        calls["P"] = calls["Probability"].map(num)
    elif use_l2:
        calls, scores, source = l2_calls, l2_pred, "model (ensemble + your rules)"
        calls["P"] = calls["Probability"].map(num)
    elif use_ens:
        calls, scores, source = ens_calls, ens_pred, "ensemble"
        calls["P"] = calls["Probability"].map(num)
    else:
        calls, scores, source = read(out / "function_evidence.csv"), read(out / "function_predictions.csv"), "pipeline"
        if calls is None or scores is None:
            sys.exit("ERROR: no calls found (output/ensemble/ensemble_calls.csv or output/function_evidence.csv)")
        calls["P"] = calls["Precision_in_testing"].map(num)
    new_calls = calls[calls["Kind"] == "prediction"].copy()
    word = "probability" if use_ens else "precision in testing"
    print(f"rice_examples_excel {__version__}: calls from the {source}")

    m_idx = master.set_index("MSU_ID") if master is not None else None
    t_idx = table.drop_duplicates("MSU_ID").set_index("MSU_ID") if table is not None else None
    s_idx = scores.drop_duplicates("MSU_ID").set_index("MSU_ID")
    lab_idx = labels.drop_duplicates("MSU_ID").set_index("MSU_ID")
    fc0 = read(out / "function_categories.csv")
    names = set(fc0["Category"]) if fc0 is not None else None
    not_cat = {"MSU_ID", "Symbol", "Symbols", "Status", "TE_related", "Predicted_functions", "All_calls",
               "Suggested_additional_functions", "Best_new_category", "Best_new_precision", "First_paper_year",
               "N_keywords", "Categories", "Found_only_by_language_model"}
    cats = [c for c in scores.columns if c in labels.columns and c not in not_cat and (names is None or c in names)]
    if not cats:
        sys.exit("ERROR: the score file has no category columns")
    studied = [g for g in lab_idx.index if g in s_idx.index]

    # ---------------- which genes: the R figure's picks, else random here
    ex_file = fig / "figure_examples.csv"
    picks = []
    if ex_file.exists():
        ex = read(ex_file)
        for c, gene, kind in zip(ex["Category"], ex["Gene"], ex["Kind"]):
            g = gene.split()[0] if gene and gene != "-" else ""
            if g and c in cats:
                picks.append((c, g, "learned" if kind.startswith("Learned") else "predicted"))
        chosen_by = f"the same genes as figure FigD8 ({ex_file.name}, R seed 42)"
    else:
        rng = np.random.default_rng(args.seed)
        for c in cats:
            kn = [g for g in studied if lab_idx.loc[g, c] == "1"]
            for g in rng.choice(kn, min(args.per_kind, len(kn)), replace=False) if kn else []:
                picks.append((c, str(g), "learned"))
            pc = new_calls[new_calls["Category"] == c]["MSU_ID"].tolist()
            for g in rng.choice(pc, min(args.per_kind, len(pc)), replace=False) if pc else []:
                picks.append((c, str(g), "predicted"))
        chosen_by = f"picked at random here (seed {args.seed}, {args.per_kind} learned + {args.per_kind} predicted per category)"

    # ---------------- per category: ranks and calibration of the studied genes
    rank_of, n_of, iso_of = {}, {}, {}
    for c in cats:
        s = np.array([num(s_idx.loc[g, c]) for g in studied])
        y = np.array([num(lab_idx.loc[g, c]) for g in studied])
        order = pd.Series(-s).rank(method="min").to_numpy()
        rank_of[c] = dict(zip(studied, order))
        n_of[c] = int((~np.isnan(s)).sum())
        iso_of[c] = isotonic_prob(s, y)

    def mget(g, col):
        if m_idx is None or g not in m_idx.index or col not in m_idx.columns:
            return ""
        return clean(m_idx.loc[g, col])

    def tget(g, col):
        if t_idx is None or g not in t_idx.index or col not in t_idx.columns:
            return ""
        return clean(t_idx.loc[g, col])

    def evidence_text(g):
        parts = []
        for col, name in (("Evidence_Coex", "Co-expression"), ("Evidence_TFBS", "Promoter / TF binding"),
                          ("Evidence_Phylogeny", "Relatives"), ("Evidence_PPI", "STRING partners"),
                          ("Coexpression_modules", "Tissue modules"), ("Studied_genes_nearby", "Studied genes nearby")):
            v = tget(g, col)
            if v and v not in ("-", "none"):
                parts.append(f"{name}: {v}")
        return " | ".join(parts)

    rows = []
    for c, g, kind in picks:
        sym = first_symbol(mget(g, "Gene_symbols")) or first_symbol(tget(g, "Gene_symbol"))
        name = sym or g
        annot = mget(g, "Annotation")
        prot = mget(g, "Protein_name")
        fam = mget(g, "Gene_family") or tget(g, "Gene_Family")
        sc = num(s_idx.loc[g, c]) if g in s_idx.index else np.nan
        all_calls = clean(s_idx.loc[g, "All_calls"]) if g in s_idx.index and "All_calls" in s_idx.columns else ""
        ev = evidence_text(g)
        summary, check = tget(g, "Prediction_Rationale"), tget(g, "Summary_check")
        row = {"Category": c, "Kind": "Learned (known gene)" if kind == "learned" else "Predicted (new gene)",
               "MSU_ID": g, "Symbol": sym, "Annotation (MSU)": annot, "Protein name (UniProt)": prot,
               "Gene family": fam}
        if kind == "learned":
            rk, n = rank_of[c].get(g, np.nan), n_of[c]
            pct = 100 * rk / n if n and np.isfinite(rk) else np.nan
            iso = iso_of[c]
            p = float(iso.predict([sc])[0]) if iso is not None and np.isfinite(sc) else np.nan
            la = lag[(lag["Category"] == c) & (lag["MSU_ID"] == g)] if lag is not None else pd.DataFrame()
            found = clean(la["Found_by"].iloc[0]) if len(la) else ""
            kw = clean(la["Keywords_matched"].iloc[0]) if len(la) else ""
            quote = clean(la["Model_quote"].iloc[0]) if len(la) else ""
            qcheck = clean(la["Model_quote_check"].iloc[0]) if len(la) else ""
            papers = clean(la["Papers_read"].iloc[0]) if len(la) else ""
            known_cats = mget(g, "Known_function_categories")
            headline = (f"rank {int(rk):,} of {n:,} studied genes (top {pct:.1f}%)" if np.isfinite(rk) else "not scored")
            expl = sentence(
                f"{name} is a known {c} gene from the literature.",
                f"It was labelled {c} by {found}." if found else "",
                f"Keywords matched: {kw}." if kw else "",
                f"The language model quoted: \"{quote[:400]}\"" + (f" (quote check: {qcheck})." if qcheck else ".") if quote else "",
                f"How well the model learned it: in cross-validation the model never saw this gene's label and still "
                f"ranked it {int(rk):,} of {n:,} studied genes for {c} (top {pct:.1f}%)." if np.isfinite(rk) else "",
                f"Studied genes that scored like it were known {c} genes {100 * p:.0f}% of the time." if np.isfinite(p) else "",
                "A low rank means its data look unlike the other known genes of this category (a 'hard' example)."
                if np.isfinite(pct) and pct > 50 else "",
                f"All its known categories: {known_cats}." if known_cats else "",
                f"Evidence the model saw: {ev}." if ev else "")
            row.update({"Score": headline, "Probability": round(p, 3) if np.isfinite(p) else None,
                        "Labelled by": found, "Keywords matched": kw, "Language-model quote": quote,
                        "Quote check": qcheck, "Papers read": papers})
        else:
            r = calls[(calls["Category"] == c) & (calls["MSU_ID"] == g)]
            r = r.iloc[0] if len(r) else pd.Series(dtype=object)
            p = num(r.get("P"))
            rel = clean(r.get("Reliability")) or ("High" if np.isfinite(p) and p >= 0.7 else "Medium")
            agree = clean(r.get("Models_agreeing"))
            pt, pf, pn, pg = (num(r.get(k)) for k in ("Trees_probability", "Formula_probability", "Network_probability",
                                                      "GNN_probability"))
            main, fb = clean(r.get("Main_data_type")), clean(r.get("Formula_breakdown"))
            nb, ms_ = clean(r.get("Network_breakdown")), clean(r.get("Model_shares"))
            pipe_ev = clean(r.get("Evidence")) if not use_ens else ""
            layer, rule_bd = clean(r.get("Layer")), clean(r.get("Rule_breakdown"))
            p_first = num(r.get("First_layer_probability"))
            by_rules = layer == "second layer"
            m_ag = re.match(r"^(\d)/(\d)$", agree)
            n_agree, n_models = (int(m_ag.group(1)), int(m_ag.group(2))) if m_ag else (None, None)
            each = f"trees {pt:.2f}, unified formula {pf:.2f}, network {pn:.2f}" if np.isfinite(pt) else ""
            if each and np.isfinite(pg):
                each += f", graph neural network {pg:.2f}"
            expl = sentence(
                f"{name} has not been studied for any function in the papers used.",
                f"The {source} predicts {c} with {word} {p:.2f} ({rel}):"
                f" among studied genes that scored like it in testing, {100 * p:.0f}% were known {c} genes."
                if np.isfinite(p) else "",
                (f"{n_agree} of the {n_models} models call it on their own ({each}); "
                 + ("all agree, the strongest kind of call." if n_agree == n_models else
                    "not all agree, so check it before testing it in the lab."))
                if n_agree is not None and each else "",
                (f"Your rules (second layer) set this call: the score splits as {rule_bd}"
                 + (f"; the first layer alone gave probability {p_first:.2f}." if np.isfinite(p_first) else ".")
                 if by_rules and rule_bd else ""),
                f"In the unified formula the score comes mostly from: {fb}." if fb else "",
                f"In the network model the support comes from: {nb}." if nb else "",
                f"Share of each model in the final score: {ms_}." if ms_ else "",
                f"Evidence: {ev or pipe_ev}." if (ev or pipe_ev) else "",
                f"Annotation: {annot}." if annot else "",
                f"All its predicted categories: {all_calls}." if all_calls else "",
                f"The pipeline's own rationale for this gene: {summary}"
                + (f" [summary check: {check}]" if check and check != "ok" else "") if summary else "")
            row.update({"Score": f"{word} {p:.2f} ({rel})" if np.isfinite(p) else "",
                        "Probability": round(p, 3) if np.isfinite(p) else None, "Reliability": rel,
                        "Models agreeing": agree,
                        "Trees probability": round(pt, 3) if np.isfinite(pt) else None,
                        "Formula probability": round(pf, 3) if np.isfinite(pf) else None,
                        "Network probability": round(pn, 3) if np.isfinite(pn) else None,
                        "GNN probability": round(pg, 3) if np.isfinite(pg) else None,
                        "Main data type": main, "Formula breakdown": fb, "Network breakdown": nb,
                        "Model shares": ms_, "Pipeline summary": summary, "Summary check": check,
                        "Layer": layer or ("first layer" if use_ens else ""), "Rule breakdown": rule_bd,
                        "First-layer probability": round(p_first, 3) if np.isfinite(p_first) else None})
        if fin_all is not None:
            fa = fin_all[fin_all["MSU_ID"] == g]
            if len(fa):
                row.update({"Best guess (final)": fa["Best_guess"].iloc[0], "Confidence (final)": fa["Confidence"].iloc[0],
                            "Abstract": fa["Abstract"].iloc[0][:MAX_CELL]})
        row.update({"Explanation": expl[:MAX_CELL], "Evidence (gene card)": ev[:MAX_CELL],
                    "Known function categories": mget(g, "Known_function_categories"),
                    "All predicted categories": all_calls,
                    "GO biological process": mget(g, "GO_biological_process")[:MAX_CELL],
                    "KEGG pathways": mget(g, "KEGG_pathways"),
                    "RAP-DB ID": first_symbol(mget(g, "RAP_IDs")) or tget(g, "RAP_ID")})
        rows.append(row)
    if not rows:
        sys.exit("ERROR: no example genes found")
    cols = ["Category", "Kind", "MSU_ID", "Symbol", "Score", "Best guess (final)", "Confidence (final)", "Abstract",
            "Explanation", "Probability", "Reliability",
            "Layer", "Rule breakdown", "First-layer probability",
            "Models agreeing", "Trees probability", "Formula probability", "Network probability", "GNN probability",
            "Main data type",
            "Formula breakdown", "Network breakdown", "Model shares", "Labelled by", "Keywords matched",
            "Language-model quote", "Quote check", "Papers read", "Annotation (MSU)", "Protein name (UniProt)",
            "Gene family", "Known function categories", "All predicted categories", "Evidence (gene card)",
            "Pipeline summary", "Summary check", "GO biological process", "KEGG pathways", "RAP-DB ID"]
    ex_df = pd.DataFrame(rows)
    ex_df = ex_df[[c for c in cols if c in ex_df.columns]]
    order = {c: i for i, c in enumerate(cats)}
    ex_df = ex_df.sort_values(["Category", "Kind"], key=lambda s: s.map(order) if s.name == "Category" else s,
                              kind="stable").reset_index(drop=True)

    # ---------------- per category
    cat_rows = []
    fc = read(out / "function_categories.csv")
    for c in cats:
        kn = int((labels[c] == "1").sum())
        nc = new_calls[new_calls["Category"] == c]
        row = {"Category": c, "Known genes": kn, "New genes predicted": len(nc),
               "Of which High (>= 0.7)": int((nc["P"] >= 0.7).sum())}
        if use_ens and "Models_agreeing" in nc.columns and len(nc):
            k = str(nc["Models_agreeing"].iloc[0]).split("/")[-1]
            row[f"Of which all {k} models agree"] = int((nc["Models_agreeing"] == f"{k}/{k}").sum())
        if ens_val is not None:
            v = ens_val[(ens_val["Category"] == c) & ens_val["Test"].str.endswith("fold cross-validation")]
            for m in ("ensemble", "trees"):
                vv = v[v["Model"] == m]
                if len(vv):
                    row[f"AUROC ({m})"] = round(num(vv["AUROC"].iloc[0]), 3)
                    row[f"AUPRC / random ({m})"] = round(num(vv["AUPRC_vs_random"].iloc[0]), 2)
        if l2_sum is not None:
            ls = l2_sum[l2_sum["Category"] == c]
            if len(ls) and clean(ls["AUPRC_gain"].iloc[0] if "AUPRC_gain" in ls.columns else ""):
                row["Second layer (your rules)"] = "used" if ls["Kept"].iloc[0] == "yes" else "not used (no gain)"
                row["AUPRC first -> second layer"] = (f"{num(ls['AUPRC_first_layer'].iloc[0]):.3f} -> "
                                                      f"{num(ls['AUPRC_second_layer'].iloc[0]):.3f}")
                row["Rules"] = clean(ls["Rules"].iloc[0])
            else:
                row["Second layer (your rules)"] = "not tested" if len(ls) else "no rules"
        if ens_sum is not None:
            ss = ens_sum[ens_sum["Category"] == c]
            if len(ss):
                row["Unified formula: main data types"] = clean(ss["Formula_top_data_types"].iloc[0])
                row["Mix of models"] = clean(ss["Mix_weights"].iloc[0])
        cat_rows.append(row)
    cat_df = pd.DataFrame(cat_rows)
    groups = read_groups(Path(args.categories))
    if groups:          # the catalog's group in front, the categories in its order
        rank = {c: i for i, c in enumerate(groups)}
        for name in ("ex_df", "cat_df"):
            df = ex_df if name == "ex_df" else cat_df
            if len(df) and "Category" in df.columns and "Group" not in df.columns:
                df.insert(0, "Group", df["Category"].map(groups).fillna(""))
                idx = np.argsort(df["Category"].map(lambda c: rank.get(c, len(rank))).to_numpy(), kind="stable")
                df = df.iloc[idx].reset_index(drop=True)
                if name == "ex_df":
                    ex_df = df
                else:
                    cat_df = df

    readme = [
        ("Example genes per function category", ""),
        ("", ""),
        ("What this is", "For every function category, a few known genes (the model learned from them) and a few "
                         "newly predicted genes, each with a full plain-language explanation."),
        ("How the genes were chosen", chosen_by + ". Random, so they are typical rather than the best examples."),
        ("Where the predictions come from", f"The {source} "
                                            f"({'output/layer2/' if use_l2 else 'output/ensemble/' if use_ens else 'output/'}). "
                                            "Keywords and papers are only the answers the models learn from, "
                                            "never their inputs."),
        ("", ""),
        ("COLUMNS", ""),
        ("Group", "The group of the category in the catalog (e.g. Abiotic stress). A general '(any)' category "
                  "holds every gene of the categories under it."),
        ("Category", "The function category (e.g. drought)."),
        ("Kind", "Learned (known gene): a studied gene known for this category, one of the examples the model "
                 "learned from. Predicted (new gene): a gene nobody has studied, predicted for this category."),
        ("Score", "Learned: its rank among all studied genes in cross-validation (the model never saw its label "
                  "when it scored it), e.g. 'rank 12 of 4,400 (top 0.3%)'. Predicted: its probability and "
                  "reliability."),
        ("Explanation", "Everything below, in sentences: why the gene is known or predicted, how sure the "
                        "model is, which models and data types support it, and the evidence."),
        ("Probability", "Among studied genes that scored about the same in testing, the share that were known "
                        "for this category (local calibration). 0.7 or more = High, 0.5-0.7 = Medium."),
        ("Models agreeing", "How many of the models (trees = the pipeline's model, unified formula, network, "
                            "graph neural network) call the gene on their own. 4/4 (or 3/3 without the GNN) is "
                            "the strongest kind of call."),
        ("Layer", "Which layer made the call: 'first layer' = the ensemble of the four models; 'second layer' = "
                  "the ensemble plus your combo rules (only for the categories where the rules tested better)."),
        ("Rule breakdown", "Second-layer calls: how the score splits over the gene's own first-layer score and the "
                           "rule inputs (another category's score, or 'A and B both high' for a pair rule), in %."),
        ("First-layer probability", "The probability the first layer alone gave this gene, for comparison."),
        ("Trees / Formula / Network / GNN probability", "Each model's own probability for this gene."),
        ("Main data type", "The data type that raises this gene's formula score the most."),
        ("Formula breakdown", "How the unified formula's score for this gene splits over the data types (%)."),
        ("Network breakdown", "How the network model's support splits over the networks' data types (%)."),
        ("Model shares", "How much each model contributes to this gene's final score (%)."),
        ("Labelled by", "Known genes: who gave the label - the keyword rules, the language model reading the "
                        "papers, or both (both = most reliable)."),
        ("Keywords matched / Language-model quote / Quote check / Papers read",
         "Known genes: the funRiceGenes keywords that matched, the sentence the language model quoted, whether "
         "the quote was found in the papers, and the papers it read."),
        ("Evidence (gene card)", "The pipeline's evidence for the gene: co-expressed known genes, promoter TF "
                                 "binding sites, close relatives, STRING partners, tissue modules, studied "
                                 "genes nearby on the chromosome."),
        ("Pipeline summary / Summary check", "The pipeline's rationale for the gene: a short summary the local "
                                             "language model wrote from the gene's evidence only, or the "
                                             "pipeline's standard sentence when there is no summary; the check "
                                             "says if a summary mentions anything that is not in the evidence "
                                             "(then do not trust that summary)."),
        ("Annotation, protein name, family, GO, KEGG, RAP-DB ID", "Reference information from MSU, UniProt, "
                                                                  "GO and KEGG."),
        ("", ""),
        ("HOW TO READ A ROW", "Learned genes show how well the model recognises real examples: a high rank "
                              "(top few %) means the model learned that category's pattern well; a low rank "
                              "marks an unusual known gene. Predicted genes are hypotheses to test: prefer "
                              "High probability, 3/3 agreement and evidence you can check (co-expressed known "
                              "genes, binding sites)."),
        ("Sheet 'Per category'", "Context: known and predicted genes per category, the models' accuracy, whether "
                                 "the second layer (your rules) is used and its AUPRC, the unified formula's main "
                                 "data types and the mix of the models."),
    ]
    readme_df = pd.DataFrame(readme, columns=["Item", "Meaning"])

    parent_of = read_parents(Path(args.categories))
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        shown(readme_df, {}).to_excel(w, sheet_name="README", index=False)
        shown(ex_df, parent_of).to_excel(w, sheet_name="Example genes", index=False)
        shown(cat_df, parent_of).to_excel(w, sheet_name="Per category", index=False)
    style(xlsx)
    print(f"{len(ex_df)} example genes in {len(set(ex_df['Category']))} categories -> {xlsx}")
    return 0


def style(path: Path) -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = load_workbook(path)
    head_fill = PatternFill("solid", fgColor="1F3B57")
    head_font = Font(bold=True, color="FFFFFF")
    learned = PatternFill("solid", fgColor="FCF1E3")
    predicted = PatternFill("solid", fgColor="E9F1FA")
    wide = {"Explanation": 90, "Evidence (gene card)": 60, "Language-model quote": 50, "Formula breakdown": 40,
            "Network breakdown": 36, "Pipeline summary": 50, "GO biological process": 40, "Papers read": 40,
            "Annotation (MSU)": 30, "Protein name (UniProt)": 30, "Meaning": 110, "Item": 34, "Score": 30,
            "Category": 22, "Kind": 20, "MSU_ID": 17, "Symbol": 12, "All predicted categories": 30,
            "Known function categories": 30, "Unified formula: main data types": 45, "Mix of models": 30,
            "Group": 22}
    for ws in wb.worksheets:
        header = [c.value for c in ws[1]]
        for j, name in enumerate(header, start=1):
            cell = ws.cell(row=1, column=j)
            cell.fill, cell.font = head_fill, head_font
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[get_column_letter(j)].width = wide.get(name, 14)
        ws.freeze_panes = "A2" if ws.title != "Example genes" else ("F2" if header and header[0] == "Group" else "E2")
        kind_col = header.index("Kind") + 1 if "Kind" in header else None
        for row in ws.iter_rows(min_row=2):
            fill = None
            if kind_col:
                v = str(row[kind_col - 1].value or "")
                fill = learned if v.startswith("Learned") else predicted if v.startswith("Predicted") else None
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if fill is not None:
                    cell.fill = fill
        if ws.title == "README":
            for row in ws.iter_rows(min_row=2):
                if row[0].value and (str(row[0].value).isupper() or row[0].row == 2):
                    row[0].font = Font(bold=True, size=12 if row[0].row == 2 else 11)
        ws.auto_filter.ref = ws.dimensions
    wb.save(path)


if __name__ == "__main__":
    sys.exit(main())
