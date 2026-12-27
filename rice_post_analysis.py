#!/usr/bin/env python3
"""
rice_post_analysis.py - which uncharacterised genes are worth studying next, and whether more
labels would make the predictions better.

It reads a finished run's output folder and changes nothing in it. Run it after the pipeline's
final step, from ~/rice_pipeline:

    python rice_post_analysis.py                        # reads output/
    python rice_post_analysis.py --out-dir output
    python rice_post_analysis.py --support-min 3        # stricter gene models
    python rice_post_analysis.py --origins 2005,2010,2015,2020 --window 5

DARK MODULES
  A co-expression module is a set of genes that rise and fall together in one tissue. Its genes are
  predicted by copying from the characterised genes inside it, so a module that holds many genes and
  almost no characterised ones cannot be predicted at all, however good its data. Those are the dark
  modules, and the gene at the centre of one (highest kME) is the cheapest experiment in the genome:
  characterise it and every other gene in the module gains a characterised neighbour.
  Leverage = silent genes / (characterised genes + 1) x coherence, counting only genes whose gene
  model is supported (a Pfam domain, a UniProt entry, a real annotation, at least 1 kb), because the
  darkest modules are otherwise full of short unannotated models that nobody studied for good reason.

WALK FORWARD
  The single time split (trained up to 2018) gives one number. This walks the whole literature:
  at each origin year only the labels published by then are known, and the next WINDOW years of
  newly characterised genes are the test set. It reports accuracy per origin and per category, and
  where the new labels landed - in modules that already held labels, or in dark ones.
  Labels are timed per gene AND category (function_label_years.csv), so a gene known since 1998
  whose drought role was shown in 2021 counts as a 2021 drought label.

Writes (in <out-dir>/post_analysis/):
  Datasheet_1_dark_modules.csv              every module, ranked by leverage, with its hub genes
  Datasheet_2_hub_candidates.csv            uncharacterised hubs, with all of their annotation
  Datasheet_3_priority_shortlist.csv        the genes to characterise first, spread over modules
  Datasheet_4_walk_forward_by_category.csv  accuracy per origin and category
  Datasheet_5_walk_forward_summary.csv      accuracy per origin, and where new labels landed
  walk_forward.pdf, label_landing.pdf, module_map.pdf   (a quick look, only if matplotlib is there)

Needs nothing the other Python stages do not already have: pandas and numpy. Like the rest of the
pipeline it leaves the drawing to R - Rscript rice_post_analysis_figures.R writes the paper's
versions of the three figures, in the same house style as rice_figures.R. If matplotlib happens to
be in the environment this script also drops a quick PDF of each; if not, it says so and carries on.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

__version__ = "2026-12-18"
TISSUES = ["Root", "Leaf", "Shoot", "Anther", "Seed", "Panicle"]


def parse_args():
    p = argparse.ArgumentParser(description="post-analysis of a finished rice_pipeline run",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out-dir", default="output", help="the run's output folder")
    p.add_argument("--support-min", type=int, default=2,
                   help="gene-model support (0-4) a gene needs before it counts as a target")
    p.add_argument("--origins", default="2005,2008,2011,2014,2017,2020",
                   help="origin years of the walk, comma separated")
    p.add_argument("--window", type=int, default=3, help="years scored after each origin")
    p.add_argument("--min-category-genes", type=int, default=25,
                   help="known genes a category needs at the first origin to enter the fixed panel")
    p.add_argument("--hub-priority", type=float, default=3.0,
                   help="priority score above which a gene enters Datasheet 2")
    p.add_argument("--hub-leverage", type=int, default=8,
                   help="silent close partners above which a gene enters Datasheet 2")
    p.add_argument("--no-figures", action="store_true",
                   help="write only the datasheets; draw them with rice_post_analysis_figures.R")
    return p.parse_args()


def find(out, name):
    """The run writes some tables at the top level and some inside a stage folder."""
    for p in [os.path.join(out, name)] + sorted(glob.glob(os.path.join(out, "*", name))):
        if os.path.isfile(p):
            return p
    sys.exit(f"ERROR: could not find {name} under {out}/ - run the pipeline's final step first")


def read(out, name, **kw):
    p = find(out, name)
    print(f"  {p}")
    return pd.read_csv(p, encoding="utf-8-sig", **kw)


def auroc(score, pos):
    pos = np.asarray(pos, bool)
    if pos.sum() == 0 or (~pos).sum() == 0:
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def memberships(gm):
    """one row per gene and tissue, from the wide gene_modules.csv"""
    out = []
    for t in TISSUES:
        if f"{t}_module" not in gm.columns:
            continue
        sub = gm[["MSU_ID", "Gene_symbol", f"{t}_module", f"{t}_kME", f"{t}_closest",
                  "Strongest_coexpression_in"]].copy()
        sub.columns = ["MSU_ID", "Symbol", "Module", "kME", "Closest", "Strongest_in"]
        sub["Tissue"] = t
        out.append(sub.dropna(subset=["Module"]))
    if not out:
        sys.exit("ERROR: gene_modules.csv holds no tissue module columns")
    return pd.concat(out, ignore_index=True)


def close_partner_leverage(long, silent_set):
    """how many silent genes name each gene among their closest partners, per tissue"""
    alias = {}
    for s, g in zip(long.Symbol.fillna(""), long.MSU_ID):
        for part in str(s).split(";"):
            if part.strip():
                alias.setdefault(part.strip(), g)
    pat = re.compile(r"([^\s;]+)\s+(-?[01]?\.?\d+)")
    edges = []
    for g, t, cl in zip(long.MSU_ID, long.Tissue, long.Closest.fillna("")):
        if g not in silent_set:
            continue
        for name, _r in pat.findall(cl):
            p = name if name.startswith(("LOC_", "Chr")) else alias.get(name)
            if p and p != g:
                edges.append((p, t, g))
    if not edges:
        return pd.DataFrame(columns=["MSU_ID", "Tissue", "Direct_leverage"])
    E = pd.DataFrame(edges, columns=["MSU_ID", "Tissue", "silent_gene"])
    return (E.groupby(["MSU_ID", "Tissue"]).silent_gene.nunique()
            .rename("Direct_leverage").reset_index())


def hub_text(d):
    d = d.sort_values(["kME", "Direct_leverage"], ascending=False).head(5)
    out = []
    for _, r in d.iterrows():
        bg = r.Best_guess_category if isinstance(r.Best_guess_category, str) else "no call"
        p = f"{r.Probability:.2f}" if pd.notna(r.Probability) else "na"
        out.append(f"{r.MSU_ID} (kME {r.kME:.2f}; {bg} p={p})")
    return "; ".join(out)


def apply_group(gb, fn):
    """groupby-apply that works before and after pandas 2.2"""
    try:
        return gb.apply(fn, include_groups=False)
    except TypeError:
        return gb.apply(fn)


def draw(dest, A, W, S):
    """Optional. The pipeline draws with R (rice_post_analysis_figures.R); this is only a quick look,
    and it is skipped without a word of complaint when matplotlib is not in the environment."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (no matplotlib in this environment - draw them with "
              "Rscript rice_post_analysis_figures.R instead)")
        return
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for _cat, d in W.groupby("category"):
        ax.plot(d.known_by_origin, d.AUROC, color="0.8", lw=0.5, zorder=1)
    ax.plot(S.genes_known, S.median_AUROC, "o-", color="#1f77b4", lw=1.6, ms=4, zorder=3, label="median")
    ax.axhline(0.5, ls="--", lw=0.5, color="0.5")
    ax.set_xlabel("genes known at the origin")
    ax.set_ylabel(f"AUROC on the next {S.attrs.get('window', 3)} years")
    ax.set_title("Does more literature make it better?", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(dest, "walk_forward.pdf")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.bar(S.origin.astype(str), S["share_in_module_with_10+_known"] * 100, color="0.35", width=0.6)
    ax.set_ylim(0, 100)
    ax.set_xlabel("origin year")
    ax.set_ylabel("% of newly studied genes")
    ax.set_title("Where the new genes landed", loc="left", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(dest, "label_landing.pdf")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    hot = A.Leverage_supported >= A.Leverage_supported.quantile(0.9)
    ax.scatter(A.studied_supported, A.silent_supported, s=10 + 60 * A.Mean_r_within,
               c=np.where(hot, "#d62728", "0.7"), edgecolor="black", linewidth=0.2, alpha=0.85)
    for _, r in A.nlargest(6, "Leverage_supported").iterrows():
        ax.annotate(r.Module, (r.studied_supported, r.silent_supported), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("symlog")
    ax.set_xlabel("characterised genes in the module")
    ax.set_ylabel("silent genes in the module")
    ax.set_title("Dark modules: many silent genes, few labels", loc="left", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(dest, "module_map.pdf")); plt.close(fig)


def main():
    a = parse_args()
    out = a.out_dir
    if not os.path.isdir(out):
        sys.exit(f"ERROR: no folder '{out}' here - run this from ~/rice_pipeline")
    dest = os.path.join(out, "post_analysis")
    os.makedirs(dest, exist_ok=True)
    origins = [int(x) for x in a.origins.split(",") if x.strip()]

    print("reading the run:")
    mods = read(out, "coexpression_modules.csv")
    gm = read(out, "gene_modules.csv")
    fp = read(out, "final_predictions_all_genes.csv", low_memory=False)
    mt = read(out, "rice_gene_master_table.csv", low_memory=False)
    ly = read(out, "function_label_years.csv")

    long = memberships(gm)
    print(f"  {len(long):,} gene-module memberships over {long.MSU_ID.nunique():,} genes, "
          f"{mods.Module.nunique()} modules in {mods.Tissue.nunique()} tissues")

    # ---- is the gene model worth an experiment at all?
    mt["len_bp"] = mt.End - mt.Start
    hyp = mt.Annotation.fillna("").str.contains("hypothetical protein|expressed protein", case=False)
    mt["Gene_model_support"] = (mt.Pfam_domains.notna().astype(int)
                                + mt.UniProt_accessions.notna().astype(int)
                                + (~hyp).astype(int)
                                + mt.len_bp.ge(1000).astype(int))

    G = (long.merge(fp.drop(columns=[c for c in ["Symbol"] if c in fp.columns]), on="MSU_ID", how="left")
             .merge(mt.drop(columns=[c for c in ["Gene_symbols"] if c in mt.columns]), on="MSU_ID", how="left"))
    G["silent"] = G.Confidence.eq("No clear signal")
    G["unstudied"] = G.Status.eq("not studied")
    G["supported"] = G.Gene_model_support >= a.support_min
    lev = close_partner_leverage(long, set(G.loc[G.silent, "MSU_ID"]))
    G = G.merge(lev, on=["MSU_ID", "Tissue"], how="left")
    G["Direct_leverage"] = G.Direct_leverage.fillna(0).astype(int)

    # ---- 1. the modules
    print("\nscoring the modules")
    agg = apply_group(G[G.Is_TE.eq("no")].groupby(["Tissue", "Module"]), lambda d: pd.Series({
        "Non_TE_genes": len(d),
        "Silent_genes": int(d.silent.sum()),
        "silent_supported": int((d.silent & d.supported).sum()),
        "studied_supported": int(((~d.unstudied) & d.supported).sum()),
        "Confident_calls": int(d.Confidence.isin(["High", "Call"]).sum()),
        "Mean_kME": round(d.kME.mean(), 3)})).reset_index()
    A = mods.merge(agg, on=["Tissue", "Module"], how="left")
    A["Known_share"] = (A.Studied_genes / A.Genes).round(3)
    A["Supported_share_of_silent"] = (A.silent_supported / A.Silent_genes.replace(0, np.nan)).round(2)
    A["Leverage"] = (A.Silent_genes / (A.Studied_genes + 1) * A.Mean_r_within).round(2)
    A["Leverage_supported"] = (A.silent_supported / (A.studied_supported + 1) * A.Mean_r_within).round(2)

    cand = G[G.unstudied & G.Is_TE.eq("no") & G.Module.notna()].merge(
        A[["Tissue", "Module", "silent_supported", "studied_supported",
           "Supported_share_of_silent", "Leverage_supported"]], on=["Tissue", "Module"], how="left")
    cand["Priority_score"] = (cand.kME * cand.silent_supported / (cand.studied_supported + 1)).round(2)

    hubs = apply_group(cand[cand.supported].groupby(["Tissue", "Module"]), hub_text)
    A = A.merge(hubs.rename("Top_unstudied_hubs").reset_index(), on=["Tissue", "Module"], how="left")
    A = A.sort_values("Leverage_supported", ascending=False)
    A.to_csv(os.path.join(dest, "Datasheet_1_dark_modules.csv"), index=False)
    print(f"  Datasheet 1: {len(A)} modules; the darkest is "
          f"{A.iloc[0].Tissue}:{A.iloc[0].Module} ({int(A.iloc[0].Genes)} genes, "
          f"{int(A.iloc[0].Studied_genes)} characterised)")

    # ---- 2. the candidate hubs
    others = apply_group(G[G.Module.notna()].groupby("MSU_ID"), lambda s: "; ".join(
        f"{t}:{m} (kME {k:.2f})" for t, m, k in zip(s.Tissue, s.Module, s.kME)))
    B = cand[(cand.Gene_model_support >= a.support_min)
             & ((cand.Priority_score >= a.hub_priority)
                | (cand.Direct_leverage >= a.hub_leverage))].merge(
        others.rename("Modules_in_all_tissues").reset_index(), on="MSU_ID", how="left")
    cols = [c for c in ["MSU_ID", "Symbol", "RAP_IDs", "UniProt_accessions", "Chrom", "Start", "End",
                        "Strand", "len_bp", "Annotation", "Protein_name", "Gene_family", "Pfam_domains",
                        "Protein_families", "GO_biological_process", "GO_molecular_function",
                        "GO_cellular_component", "KEGG_pathways", "Tissue_specificity", "Induction",
                        "Expression_data", "Predicted_mean_expression", "Gene_model_support", "N_papers",
                        "Paper_years", "Status", "Best_guess_category", "Best_guess_level", "Probability",
                        "Precision_in_testing", "Lift_vs_chance", "Confidence", "Runner_up", "Other_calls",
                        "Main_data_type", "Caution", "Evidence", "Tissue", "Module", "kME", "Strongest_in",
                        "Closest", "Direct_leverage", "Priority_score", "silent_supported",
                        "studied_supported", "Supported_share_of_silent", "Leverage_supported",
                        "Modules_in_all_tissues"] if c in B.columns]
    B = B[cols].sort_values(["Priority_score", "Direct_leverage"], ascending=False)
    B.to_csv(os.path.join(dest, "Datasheet_2_hub_candidates.csv"), index=False)
    print(f"  Datasheet 2: {len(B):,} rows over {B.MSU_ID.nunique():,} genes")

    # ---- 3. the shortlist
    best = A.nlargest(15, "Leverage_supported")[["Tissue", "Module"]]
    short = (B[B.Gene_model_support >= 3].merge(best, on=["Tissue", "Module"])
             .sort_values(["Module", "Priority_score", "Direct_leverage", "kME"],
                          ascending=[True, False, False, False])
             .groupby(["Tissue", "Module"]).head(4)
             .sort_values(["Leverage_supported", "Priority_score"], ascending=False))
    short.to_csv(os.path.join(dest, "Datasheet_3_priority_shortlist.csv"), index=False)
    print(f"  Datasheet 3: {len(short)} genes in {short.Module.nunique()} modules, "
          f"{short.Tissue.nunique()} tissues")

    # ---- 4/5. the walk
    ly = ly[ly.Category.ne("(any keyword)")].dropna(subset=["First_year"]).copy()
    ly["First_year"] = ly.First_year.astype(int)
    ly = ly[ly.MSU_ID.isin(set(long.MSU_ID))]
    panel = ly[ly.First_year <= origins[0]].groupby("Category").MSU_ID.nunique()
    panel = sorted(panel[panel >= a.min_category_genes].index)
    if not panel:
        sys.exit(f"ERROR: no category has {a.min_category_genes} known genes by {origins[0]} - "
                 "start the walk later with --origins")
    print(f"\nwalking forward: {len(panel)} categories in the fixed panel, "
          f"origins {origins}, {a.window}-year windows")
    allgenes = sorted(set(long.MSU_ID))
    size = long.groupby(["Tissue", "Module"]).MSU_ID.nunique().rename("n").reset_index()
    rows, summary = [], []
    for Y in origins:
        known = ly[(ly.First_year <= Y) & ly.Category.isin(panel)]
        fut = ly[(ly.First_year > Y) & (ly.First_year <= Y + a.window) & ly.Category.isin(panel)]
        dens = (long.merge(known[["MSU_ID", "Category"]], on="MSU_ID")
                .groupby(["Tissue", "Module", "Category"]).MSU_ID.nunique()
                .rename("known_c").reset_index().merge(size, on=["Tissue", "Module"]))
        dens["density"] = dens.known_c / dens.n
        sc = long.merge(dens[["Tissue", "Module", "Category", "density"]], on=["Tissue", "Module"])
        sc["s"] = sc.density * sc.kME
        best_s = sc.groupby(["MSU_ID", "Category"]).s.max().reset_index()
        kn = set(zip(known.MSU_ID, known.Category))
        ft = set(zip(fut.MSU_ID, fut.Category))
        for cat in panel:
            b = best_s[best_s.Category.eq(cat)].set_index("MSU_ID").s.reindex(allgenes).fillna(0)
            elig = [g for g in allgenes if (g, cat) not in kn]
            y = np.array([(g, cat) in ft for g in elig])
            if y.sum() < 5:
                continue
            top = b.loc[elig].nlargest(100).index
            rows.append({"origin": Y, "category": cat,
                         "known_by_origin": known[known.Category.eq(cat)].MSU_ID.nunique(),
                         "new_in_window": int(y.sum()),
                         "AUROC": auroc(b.loc[elig].to_numpy(), y),
                         "precision_top100": float(np.mean([(g, cat) in ft for g in top])),
                         "chance_precision": float(y.mean())})
        known_g, new_g = set(known.MSU_ID), set(fut.MSU_ID) - set(known.MSU_ID)
        mk = (long[long.MSU_ID.isin(known_g)].groupby(["Tissue", "Module"])
              .MSU_ID.nunique().rename("known_then"))
        per_gene = (long[long.MSU_ID.isin(new_g)].merge(mk, on=["Tissue", "Module"], how="left")
                    .groupby("MSU_ID").known_then.max().fillna(0))
        sub = pd.DataFrame([r for r in rows if r["origin"] == Y])
        summary.append({"origin": Y, "test_window": f"{Y + 1}-{Y + a.window}",
                        "labels_known": len(known), "genes_known": known.MSU_ID.nunique(),
                        "categories_scored": len(sub),
                        "new_pairs_tested": int(sub.new_in_window.sum()),
                        "median_AUROC": round(sub.AUROC.median(), 4),
                        "share_categories_AUROC_ge_0.70": round((sub.AUROC >= 0.70).mean(), 2),
                        "new_genes": len(per_gene),
                        "share_in_module_with_10+_known": round(float((per_gene >= 10).mean()), 3)
                        if len(per_gene) else np.nan,
                        "share_in_module_with_0_known": round(float((per_gene == 0).mean()), 3)
                        if len(per_gene) else np.nan,
                        "median_known_in_their_module": int(per_gene.median()) if len(per_gene) else 0})
        print(f"  {Y}: {summary[-1]['genes_known']:>5,} genes known -> "
              f"median AUROC {summary[-1]['median_AUROC']:.3f} on {summary[-1]['new_pairs_tested']:,} "
              f"new labels; {summary[-1]['share_in_module_with_10+_known']:.0%} of the new genes fell "
              "in modules that already held 10+ labels")
    W = pd.DataFrame(rows)
    W["lift_top100"] = (W.precision_top100 / W.chance_precision).round(2)
    W.round(4).to_csv(os.path.join(dest, "Datasheet_4_walk_forward_by_category.csv"), index=False)
    S = pd.DataFrame(summary)
    S.attrs["window"] = a.window
    S.to_csv(os.path.join(dest, "Datasheet_5_walk_forward_summary.csv"), index=False)

    if a.no_figures:
        print("\nfigures left to rice_post_analysis_figures.R")
    else:
        print("\ndrawing a quick look (the paper's figures come from "
              "rice_post_analysis_figures.R)")
        draw(dest, A, W, S)
    print(f"\ndone -> {dest}/")
    for f in sorted(os.listdir(dest)):
        print("   ", f)


if __name__ == "__main__":
    main()
