#!/usr/bin/env python3
"""
rice_clean.py - tidy the project folder before a fresh run. Keeps the master data; moves old results
and files that are no longer used into one dated folder NEXT TO the project. Nothing is deleted: when
the new run looks right, delete that folder yourself (the last line tells you how).

    cd ~/rice_pipeline
    python rice_clean.py              # shows what is kept and what would be moved; changes nothing
    python rice_clean.py --go         # moves them (asks once more; add --yes to skip the question)

    --everything   also move the slow caches: OGR and ESM-2 embeddings (GPU hours), BLAST results and
                   the language model's readings. The next run then redoes them; the results are the same.
    --to DIR       where the old files go (default: ../rice_pipeline_old_<date-time>)

KEPT (master data)
  every input of rice_pipeline.py: MSU locus info and GFF, genome, RAP-DB tables, funRiceGenes tables,
  UniProt, KEGG, STRING, JASPAR, PlantTFDB motifs, GO slim, expression table, experiment sheet, atlas;
  the OGR model folder (models/); the files you can edit (data/function_categories.tsv,
  data/conditions.tsv, data/layer2_rules.tsv); the scripts; and, unless --everything, the slow caches
  (ogr_embeddings/, features/esm/, features/blast/, features/llm_*.jsonl).
MOVED
  output/ (every result, table and figure), the rest of features/ (remade in minutes), the files the
  pipeline remakes (data/rice_genes.bed, data/rice_gene_lengths.tsv, data/rice_proteins.faa), logs,
  Python caches, files the pipeline no longer uses, older copies of the scripts.
Anything else is KEPT and listed as "not sure", so you can move it by hand if it is junk.

Before moving, the options of your last pipeline run (output/run_status.json) are saved to
master_pipeline_args.txt, which rice_master.sh uses for the fresh run (edit it to change them).
"""
import argparse
import fnmatch
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = ["rice_pipeline.py", "rice_contribution.py", "rice_ensemble.py", "rice_layer2.py", "rice_final.py",
           "rice_omics_check.py", "rice_examples_excel.py",
           "rice_figures.R", "rice_source_data.py", "rice_master.sh", "rice_clean.py", "master_pipeline_args.txt",
           "README_master.txt", "README_v2.txt"]
INPUTS = [  # names and patterns of master data (project folder and data/)
    "all.locus_brief_info.txt", "*locus_brief_info*", "rap_msu.txt", "RAP-MSU*", "rice_kegg_pathways.txt",
    "kegg_pathway_names.txt", "kegg_pathway_list.txt", "uniprot_rice.tsv", "rap_ncbi_biomart.tsv",
    "rap_ncbi_conversion*", "*ensembl_to_ncbi*", "mart_export*", "reference.table.txt", "geneInfo*",
    "genefam*", "famInfo*", "geneKeyword*", "JASPAR*", "jaspar*", "*TF_binding_motifs*", "IRGSP-1.0*",
    "rap_rice*", "*GOSlim*", "osa1_r7*", "msu_rice.gff3", "*all_models.gff3*", "*.gff3", "*.gff3.gz",
    "reads.csv", "metadata.csv", "metadata.tsv", "metadata.txt", "metadata.xlsx", "atlas*", "39947.*",
    "*.fa", "*.fa.gz", "*.fasta", "*.fasta.gz", "*.fna.gz", "function_categories.tsv", "conditions.tsv",
    "layer2_rules.tsv", "all.pep*"]
REMADE = ["rice_genes.bed", "rice_gene_lengths.tsv", "rice_proteins.faa"]           # data/, by the pipeline
OBSOLETE = ["unreviewed_rice.json", "uniprot_to_ncbi_mapping.tsv", "kegg_ncbi_to_rap.txt", "rice_annotations.bed",
            "final_integrated_rice.csv", "download_uniprot*.py", "inspect_data.py", "map_uniprot_to_ncbi.py",
            "integrate*.py", "debug_integrate.py", "parse_gff.py", "train_predict_ogr.py", "run_function_tests.py"]
JUNK = ["*.log", "nohup.out", "file_report.txt", "Rplots.pdf", "master_status.txt", ".master.pid", "*.pyc", "*.bak",
        "*~", "*.orig", "*.tmp", "*.part", "*:Zone.Identifier", ".crash_traceback.txt", "core"]
DELIVERIES = ["rice_*.tar.gz", "rice_*.tgz", "rice_*.zip", "*.patch"]   # script bundles, already unpacked
OLD_COPIES = ["rice_pipeline*.py", "rice_contribution*.py", "rice_ensemble*.py", "rice_layer2*.py", "rice_final*.py",
              "rice_omics_check*.py",
              "rice_examples_excel*.py", "rice_figures*.R", "rice_source_data*.py", "rice_master*.sh", "rice_clean*.py"]
JUNK_DIRS = ["output", "__pycache__", "logs", ".ipynb_checkpoints"]
SLOW = {"ogr_embeddings": "OGR DNA embeddings (GPU)", "features/esm": "ESM-2 protein embeddings (GPU)",
        "features/blast": "BLAST / DIAMOND protein searches", "features/llm_labels.jsonl": "language model: paper readings",
        "features/llm_conditions.jsonl": "language model: experiment groups",
        "features/llm_summaries.jsonl": "language model: card summaries",
        "features/llm_evidence_types.jsonl": "language model: evidence types of the conflicts"}


def match(name, patterns):
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def size_of(p: Path) -> int:
    if p.is_symlink() or p.is_file():
        try:
            return p.lstat().st_size
        except OSError:
            return 0
    total = 0
    for root, _, files in os.walk(p, followlinks=False):
        for f in files:
            try:
                total += (Path(root) / f).lstat().st_size
            except OSError:
                pass
    return total


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def classify(root: Path, everything: bool):
    keep, move, unsure = [], [], []

    def slow(rel, p):
        (move if everything else keep).append((rel, p, ("slow cache, moved (--everything): " if everything else
                                                         "slow cache: ") + SLOW[rel]))

    for p in sorted(root.iterdir(), key=lambda x: x.name.lower()):
        name, rel = p.name, p.name
        if name in SCRIPTS:
            keep.append((rel, p, "script / settings"))
        elif rel in SLOW:
            slow(rel, p)
        elif p.is_dir() and name in JUNK_DIRS:
            move.append((rel, p, "old results" if name == "output" else "logs / caches"))
        elif p.is_dir() and name == "models":
            keep.append((rel, p, "OGR model"))
        elif p.is_dir() and name in ("data", "features"):
            for q in sorted(p.iterdir(), key=lambda x: x.name.lower()):
                r = f"{name}/{q.name}"
                if r in SLOW:
                    slow(r, q)
                elif name == "features":
                    move.append((r, q, "made by the pipeline (minutes)"))
                elif q.name in REMADE:
                    move.append((r, q, "made by the pipeline (minutes)"))
                elif match(q.name, OBSOLETE):
                    move.append((r, q, "no longer used"))
                elif match(q.name, JUNK):
                    move.append((r, q, "log / temporary file"))
                elif match(q.name, INPUTS):
                    keep.append((r, q, "master data"))
                else:
                    unsure.append((r, q, "not sure (kept)"))
        elif match(name, OBSOLETE):
            move.append((rel, p, "no longer used"))
        elif match(name, JUNK):
            move.append((rel, p, "log / temporary file"))
        elif match(name, OLD_COPIES):
            move.append((rel, p, "older copy of a script"))
        elif p.is_file() and match(name, DELIVERIES):
            move.append((rel, p, "script bundle (already unpacked)"))
        elif match(name, INPUTS):
            keep.append((rel, p, "master data"))
        elif name.startswith("rice_pipeline_old_"):
            keep.append((rel, p, "an earlier clean-up folder"))
        else:
            unsure.append((rel, p, "not sure (kept)"))
    return keep, move, unsure


def running_jobs():
    try:
        out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    me = str(os.getpid())
    return [ln.strip() for ln in out.splitlines()[1:]
            if any(s in ln for s in ("rice_pipeline.py", "rice_ensemble.py", "rice_layer2.py", "rice_contribution.py",
                                     "rice_final.py", "rice_omics_check.py",
                                     "rice_figures.R", "rice_master.sh"))
            and not ln.strip().startswith(me + " ") and "rice_clean.py" not in ln]


def save_last_args(root: Path, write=True):
    """The options of the last pipeline run -> master_pipeline_args.txt (unless it exists)."""
    dest = root / "master_pipeline_args.txt"
    if dest.exists():
        return f"kept your {dest.name}: {dest.read_text(encoding='utf-8').strip() or '(no options)'}"
    st = root / "output" / "run_status.json"
    words = []
    if st.exists():
        try:
            cmd = json.loads(st.read_text(encoding="utf-8")).get("command", "")
            words = shlex.split(cmd)[2:] if cmd.startswith("python") else []
        except Exception:
            words = []
    opts, skip = [], False
    steps = {"all", "check", "inspect", "status", "download", "integrate", "bed", "embed", "train", "llm-labels",
             "labels", "motifs", "proteins", "blast", "protein-embed", "ppi", "coexp", "function", "cards",
             "report", "export", "label-list", "search", "selftest"}
    for w in words:
        if skip:
            skip = False
            continue
        if w == "--from":
            skip = True
            continue
        if w.startswith("--from="):
            continue
        if not opts and w in steps:
            continue
        opts.append(w)
    if not write:
        return (f"{dest.name} will hold the options of your last pipeline run: {' '.join(opts) or '(none)'}"
                if st.exists() else f"{dest.name} will be empty (no earlier run found): the pipeline's defaults")
    dest.write_text(" ".join(shlex.quote(w) for w in opts) + "\n", encoding="utf-8")
    return (f"wrote {dest.name} with the options of your last pipeline run: {' '.join(opts) or '(none)'}"
            if st.exists() else f"wrote an empty {dest.name} (no earlier run found): the pipeline's defaults")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="move the files (without it: only show the plan)")
    ap.add_argument("--yes", action="store_true", help="with --go: do not ask again")
    ap.add_argument("--everything", action="store_true", help="also move the slow caches (embeddings, BLAST, LLM)")
    ap.add_argument("--to", default="", help="folder for the old files (default ../rice_pipeline_old_<date-time>)")
    args = ap.parse_args()
    root = Path.cwd()
    if not (root / "rice_pipeline.py").exists():
        sys.exit("ERROR: run this inside the project folder (the one with rice_pipeline.py): cd ~/rice_pipeline")
    jobs = running_jobs()
    if jobs:
        print("A pipeline job is still running; stop it first (or wait for it):")
        for j in jobs:
            print("   ", j)
        sys.exit(1)
    keep, move, unsure = classify(root, args.everything)
    print(f"project: {root}\n")
    for title, items in (("KEEP (master data)", keep), ("MOVE (old results, junk)", move), ("NOT SURE (kept)", unsure)):
        total = 0
        print(title)
        for rel, p, why in items:
            s = size_of(p)
            total += s
            print(f"  {rel + ('/' if p.is_dir() else ''):58s} {human(s):>9s}   {why}")
        print(f"  {'':58s} {human(total):>9s}   in all\n" if items else "  (nothing)\n")
    if not move:
        print("Nothing to move: the folder is already clean.")
        return 0
    dest = Path(args.to).expanduser() if args.to else root.parent / f"rice_pipeline_old_{time.strftime('%Y%m%d-%H%M')}"
    if not args.go:
        print(save_last_args(root, write=False))
        print(f"\nNothing was changed. To move the MOVE list to {dest}/ run:\n    python rice_clean.py --go")
        return 0
    if not args.yes:
        ans = input(f"Move {len(move)} items to {dest}/ ? Type yes: ").strip().lower()
        if ans not in ("yes", "y"):
            print("Nothing was changed.")
            return 0
    print(save_last_args(root))
    dest.mkdir(parents=True, exist_ok=True)
    same_disk = os.stat(dest).st_dev == os.stat(root).st_dev
    if not same_disk:
        print("note: that folder is on another disk, so the files are copied (slower)")
    for rel, p, _ in move:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(target))
        print(f"  moved {rel}")
    (root / "output").mkdir(exist_ok=True)
    print(f"\nDone: {len(move)} items moved to {dest}/")
    print(f"When the new run looks right, delete them for good with:\n    rm -rf {shlex.quote(str(dest))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
