#!/usr/bin/env python3
"""
rice_pipeline.py - the rice gene pipeline in one script: gene IDs and annotation, expression
prediction with OneGenome-Rice (OGR), and function prediction for genes nobody has studied yet.

Replaces download_uniprot*.py, inspect_data.py, map_uniprot_to_ncbi.py, integrate*.py,
debug_integrate.py, parse_gff.py and train_predict_ogr.py.

THE IDEA OF THE FUNCTION PART
  Genes whose function is known from papers (funRiceGenes keywords such as "drought tolerance" or
  "grain size") are the examples. For every gene the pipeline collects evidence that does NOT come
  from those papers: its expression pattern and which genes share it (co-expression), its STRING
  protein links (without text-mining, which reads the same papers), the transcription-factor
  binding motifs in its promoter (JASPAR), its protein domains (Pfam) and two learned summaries of
  its sequence (OGR for DNA, ESM-2 for protein). One model per function category learns how the
  known examples differ from the other studied genes, is tested on genes it was not trained on,
  and then scores every unstudied gene, with the evidence behind each high score.

STEPS   `python rice_pipeline.py check` first, then `python rice_pipeline.py all`
        (`all --from coexp` re-runs coexp and every step after it)
  check          lists every input file and package: found or missing, which step needs it, where to get it
  inspect        describes every file in the project folder and its subfolders (type, size, first lines,
                 FASTA headers) and saves the report as file_report.txt; changes nothing
  status         where a running (or the last) run is: each step done / running / to do, the running
                 step's progress, speed and finish time, and the whole run's ETA (from this step's
                 speed and the earlier run's step times). From a second terminal:
                   watch -n 30 python rice_pipeline.py status
                 Every long step also logs 'done / total, speed, about X left (ETA hh:mm)'. The
                 status is refreshed every 30 s with the CPU and memory in use; a step silent for
                 20 min is flagged (still computing, or stuck) and where the code is waiting is
                 saved in output/stuck_where.txt; a hard crash leaves output/.crash_traceback.txt.
  download       UniProt rice entries (with Pfam domains), Ensembl RAP->NCBI GeneID table, KEGG pathway
                 tables, funRiceGenes tables, JASPAR plant motifs, STRING rice protein links. Files that
                 already exist are reused; delete one to fetch it again.
  integrate      MSU locus -> RAP-DB ID -> NCBI GeneID -> KEGG pathway; UniProt entries (names, keywords,
                 GO terms, function, domains) and funRiceGenes literature (symbols, families, keywords)
  bed            gene coordinates (BED6) and gene lengths (exons) from the MSU GFF3
  embed          OGR embedding of a window around each gene's TSS, averaged over the whole window and,
                 separately, over the promoter (-1500..+500 bp). GPU; cached, resumable.
  train          expression model on the embeddings, checked on held-out chromosomes against a simple
                 k-mer baseline, then used to predict genes that have no expression data
  llm-labels     optional (needs --llm-model and a running Ollama): a local language model reads each
                 studied gene's keywords, paper titles and evidence sentences and picks its categories
                 from the categories file, quoting the words that show each one; a category counts only
                 when its quote is really in the gene's papers. Studied genes with papers but no
                 keywords (about a quarter of funRiceGenes) are read from their abstracts
                 (reference.table.txt; --llm-abstracts). Also one sentence on what the papers found.
                 Cached and resumable. Only used as labels and on the cards, never as evidence for a
                 prediction.
  labels         known functions: funRiceGenes keywords grouped into categories (drought, blast, grain
                 size, ...) by data/function_categories.tsv, which is written the first time and can
                 be edited; combined with the llm-labels categories when that step was run
                 (--label-source), with a report of where the two agree (label_agreement.csv)
  motifs         transcription-factor binding sites (JASPAR plant motifs, and rice TF motifs from
                 PlantTFDB when present) in each promoter (-3000..+200 bp around the TSS), counted with
                 an exact p-value cut-off (p <= 1e-4), and 'strong' sites at a 10x stricter one; sites
                 within 1 kb of the TSS are counted apart too (--motif-near), as most working sites
                 sit there and the extra 2 kb mostly adds chance matches
  proteins       protein sequence of each gene, translated from the GFF3 CDS lines and the genome
  blast          each MSU protein searched (DIAMOND, or NCBI BLAST+ blastp) against the RAP-DB proteins,
                 the STRING rice proteins and the other MSU proteins: the same gene in RAP-DB (>= 98%
                 identical) gives its RAP ID and name, STRING proteins the ID tables miss are placed, and
                 relatives (>= 30% identical) are listed with their names and known functions
  protein-embed  ESM-2 protein language model embedding of each protein. GPU; cached, resumable.
  ppi            STRING protein links mapped to MSU loci, scored without the text-mining and curated-
                 database channels (those come from the same papers as the labels)
  coexp          co-expression: each gene's most similar genes across your experiments (+ any atlas); and
                 from the experiment sheet, expression per tissue and the change under each condition:
                 samples are grouped by experiment name (replicates together) within a batch (same
                 tissue, stage, read length, layout = one study) and each treated group is compared with
                 the control groups of its own batch, matched by genotype and time point. How every
                 group was read is written to data/conditions.tsv, where it can be corrected: the rules
                 first, the language model (--llm-model) only for groups the rules cannot use, its other
                 readings noted for you to check. Runs listed twice are used once.
                 Per tissue (tissues with --tissue-min-samples, each study's own average taken out
                 first): each gene's closest partners in that tissue, modules (groups of genes co-
                 expressed with each other) with hub genes, known functions, candidate regulator TFs
                 (binding sites near the TSS + following the module) and whether they hold in the other
                 tissues; and gene pairs strong in one tissue and weak in another, with TFs that could
                 explain the difference (on in that tissue, following both genes there).
  function       one model per category trained on the characterised genes, tested three ways
                 (cross-validation; genes with no known relative; genes first published after a
                 cut-off year, learning only from older papers), compared with each data type alone,
                 then used to score every uncharacterised gene. Data types: expression and
                 co-expression, STRING links, protein domains, promoter motifs and known TF binding
                 sites (within 1 kb and 1-3 kb upstream, apart), OGR and ESM-2 embeddings, MSU GO
                 slim + KEGG + Arabidopsis homolog, gene structure and protein signals (TM, signal
                 peptide, EAR, nuclear signal), the chromosome region (functions of genes within
                 100 kb, local co-expression, tandem copies) and BLAST relatives (closer relatives
                 count more). Paper keywords and the
                 language model's reading are the answers it learns, never inputs
  cards          one card per gene, like an annotation table: known function, predicted functions with
                 the precision measured in testing, and the evidence (co-expression, TF binding,
                 protein relatives, STRING partners, studied genes nearby), GO terms, KEGG pathways
                 known and predicted from the gene's neighbours; with --llm-model, a short summary
                 written by a local Ollama model from the card's facts only. Also written in the
                 25-column layout of the earlier annotation table (gene_function_table.csv)
  report         one row per MSU locus combining everything above
  export         the full lists behind every summary table (every score, call, test, module member,
                 co-expression link, tissue-specific pair, protein hit, ...) into output/full/, with a
                 README.csv of every output file; reads the run's files only, so it can also be run on
                 its own at any time (python rice_pipeline.py export)
  label-list     writes output/label_agreement_genes.csv from the labels step's outputs (also written by
                 labels): every gene and category with who found it; safe while another run is going
  search         genes whose symbols, keywords, GO terms, functions or pathways match what you look for:
                   python rice_pipeline.py search --query "blast|sheath blight"
  selftest       loads OGR and ESM-2 the way embed / protein-embed do, runs them on test sequences and
                 reports speed, GPU memory and the expected run time (not part of 'all')

FILES
  Inputs you already have:
    all.locus_brief_info.txt   MSU locus info                     integrate, report, TE flags
    rap_msu.txt                RAP-DB <-> MSU ID table            integrate, train, ppi
    rice_kegg_pathways.txt     KEGG gene -> pathway links         integrate (re-downloaded if missing)
    data/msu_rice.gff3         MSU gene annotation                bed, proteins
    data/osa1_r7.asm.fa.gz     MSU7 / IRGSP-1.0 genome            embed, train, motifs, proteins
    data/reads.csv             expression table, genes x experiments            train, coexp
    data/metadata.csv          experiment sheet (.csv/.tsv/.xlsx): 'Experiment ID' -> 'Experiment name';
                               with 'Tissue' and 'Treatment' columns, also expression per tissue and
                               the change under each treatment                 train, coexp
    models/OneGenomeRice_model/  OGR model from Hugging Face, loaded with transformers   embed
                               (hf download ZhejiangLab/OneGenome-Rice --local-dir models/OneGenomeRice_model)
    IRGSP-1.0_protein_<date>.fasta.gz   (optional) RAP-DB proteins, rapdb.dna.naro.go.jp > Download   blast
    IRGSP-1.0_representative_<date>.tar.gz (or rap_rice.gz)   (optional) RAP-DB annotation: names,
                               symbols, GO and positions of RAP genes, for the output   blast, cards
    osa1_r7.all_models.GOSlim.txt   (optional) MSU GO slim from Arabidopsis homologs   function, cards
    Osj_TF_binding_motifs.meme.gz, Osj_TF_binding_motifs_information.txt   (optional, PlantTFDB)
                               rice TF motifs, each tied to the rice TF gene that binds it: gives the
                               "binding sites of TFs already known for this function" evidence   motifs
  Files are looked for under these names in the project folder and in data/; other names and places
  of the same files are found too (JASPAR*plants*.zip, kegg_pathway_list.txt, rap_ncbi_conversion*,
  models/*/config.json ...), and the paths used are printed.
    geneInfo_fun.txt, genefam_fun.txt, geneKeyword.table.txt (or geneKeywordfun.txt)
                               funRiceGenes: characterised genes, gene families, literature
                               keywords (the original names geneInfo.table.txt and
                               famInfo.table.txt work too, in the project folder or data/)  integrate
  Downloaded by the download step (needs internet):
    rap_ncbi_biomart.tsv       RAP -> NCBI GeneID (Ensembl Plants BioMart)
    kegg_pathway_names.txt     KEGG pathway names
    uniprot_rice.tsv           UniProt rice entries with names, keywords, GO terms, function, tissue
                               specificity, induction and Pfam domains (an older copy without Pfam
                               is replaced)
    reference.table.txt        funRiceGenes paper list (adds year and journal to keywords)
    data/jaspar_plants.txt     JASPAR 2026 CORE plant motifs, non-redundant
    data/39947.protein.links.detailed.v12.5.txt.gz, data/39947.protein.aliases.v12.5.txt.gz
                               STRING 12.5 rice (Oryza sativa Japonica, taxon 39947) protein links
                               with a score per evidence channel, and STRING's ID table (the plain
                               39947.protein.links file has only the total score, text-mining
                               included, and cannot be used)
    data/39947.protein.sequences.v12.5.fa.gz   STRING rice japonica protein sequences   blast
                               (39946 is indica: not the same proteins)
  Optional:
    data/atlas.tsv             a public expression atlas (genes x samples, TPM or FPKM, MSU or RAP
                               IDs) for better co-expression; several files: --atlas a.tsv,b.tsv
    ESM-2 protein model        downloaded by transformers the first time protein-embed runs
                               (facebook/esm2_t33_650M_UR50D, about 2.5 GB), or --esm-model FOLDER
  Made by the pipeline:
    data/rice_genes.bed, data/rice_gene_lengths.tsv    bed step
    data/rice_proteins.faa     proteins step
    data/function_categories.tsv   labels step (default categories; edit to change them)
    data/conditions.tsv        coexp step: what each sample group is and its controls (edit to correct)
    ogr_embeddings/            embed step; outside output/ so clearing outputs never deletes GPU work
    features/                  motif counts, STRING links, co-expression, protein embeddings
  No longer needed: unreviewed_rice.json, uniprot_to_ncbi_mapping.tsv, kegg_ncbi_to_rap.txt,
    data/rice_annotations.bed, final_integrated_rice.csv. A rap_ncbi_conversion_*.txt.gz file is
    used in place of the BioMart table when it holds RAP -> NCBI pairs; when it does not (a saved
    web page, say), the download step fetches the BioMart table instead.

MAIN OUTPUTS (output/)
  rice_gene_master_table.csv   one row per MSU locus (1-based coordinates, as in genome browsers)
  kegg_pathways_by_gene.csv    gene-pathway pairs with pathway names, no duplicate rows
  uniprot_by_gene.csv          UniProt entry -> MSU locus links, with how each link was made
  gene_keywords.csv            literature keywords per gene, with paper title, year and evidence
  gene_papers.csv              every gene-paper link (by keyword rows or gene symbol), with the abstract
  search_<words>.csv           results of the search step
  unannotated_predictions.csv  predicted expression for genes missing from the expression table
  validation_metrics.csv       held-out accuracy: OGR vs k-mer baseline, all genes and non-TE genes
  function_categories.csv      categories, known genes per category, which ones were modelled
  function_labels.csv          the known genes and their categories (what the model learns from)
  llm_gene_labels.csv          categories and a one-line summary from the language model (llm-labels)
  label_agreement.csv          per category: genes found by the keyword patterns, by the language
                               model, by both, with examples of each disagreement
  label_agreement_genes.csv    the full list: every gene and category, who found it, the keywords
                               that matched, the model's quote (label-list writes it at any time)
  function_validation.csv      how well each category is predicted, per test and per data type
  function_predictions.csv     a score per gene and category, and the confident calls
  function_top_candidates.csv  best uncharacterised candidates per category, with the evidence
  function_evidence.csv        the evidence behind every confident call
  gene_function_cards.csv      one card per gene (cards step)
  gene_function_table.csv      the same in the 25-column layout of the earlier annotation table, every
                               confidence measured in testing (cards step)
  protein_matches.csv          per MSU protein: the same gene in RAP-DB and STRING, the closest relatives
  kegg_neighbourhood_predictions.csv  pathways enriched among each gene's neighbours, with precision
  motif_summary.csv            per motif: score cut-off and how many promoters have a site
  coexpression_modules.csv     per tissue: modules, hub genes, known functions, candidate regulator TFs,
                               whether each module holds in the other tissues
  gene_modules.csv             per gene: its module, kME and closest partners in each tissue
  differential_coexpression.csv  gene pairs co-expressed in one tissue and not another, with TFs that
                               could explain it
  run_summary.json             counts and settings from every step
  full/                        the full lists for your own analyses (export step; full/README.csv)

Expression is modelled on a log scale: raw counts -> log1p(TPM) using exon lengths from the GFF,
TPM/FPKM -> log1p, values that already look log-scaled are left alone (see --expr-transform).
Predictions are on that same scale.

Requires pandas, numpy, requests, openpyxl and scikit-learn; torch and transformers only for the
embed and protein-embed steps (flash-attn is optional: without it PyTorch's own attention is used).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib
import importlib.util
import io
import json
import math
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import warnings
import zipfile
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd

__version__ = "2026-11-13f"
STEPS = ["download", "integrate", "bed", "embed", "train", "llm-labels", "labels", "motifs", "proteins", "blast",
         "protein-embed", "ppi", "coexp", "function", "cards", "report", "export"]
HTTP_TIMEOUT = (30, 300)                  # seconds: (connect, read)
PROMOTER_UP, PROMOTER_DOWN = 1500, 500    # promoter region, bp upstream / downstream of the TSS
MODEL_LABELS = {"ogr": "OGR", "kmer": "k-mer baseline"}


class PipelineError(Exception):
    """A problem with inputs or settings; printed as a message without a traceback."""


class MissingDependency(PipelineError):
    """Something optional is not available here (torch, transformers, the OGR model, embeddings)."""


# --------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------

def log(step: str, msg: str) -> None:
    print(f"[{step}] {msg}", flush=True)
    if "MONITOR" in globals():
        MONITOR.line(f"[{step}] {msg.strip()}")


def _free_memory() -> None:
    """Between steps: give back what the finished step held (big arrays, the GPU models' memory)."""
    import gc
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def stage(step: str, text: str) -> None:
    """What a long step is doing right now: shown in the run status, not printed in the log."""
    if "MONITOR" in globals():
        MONITOR.line(f"[{step}] {text}")


def require_files(step: str, files) -> None:
    missing = [f"{label}: {path}" for label, path in files if not path or not Path(path).exists()]
    if missing:
        raise PipelineError(f"{step}: missing input file(s)\n  " + "\n  ".join(missing)
                            + "\n  (run `python rice_pipeline.py check` to see where to get them)")


def open_text(path):
    """Open a text file, gunzipping when the content is gzip whatever the extension says
    (rap_ncbi_conversion_*.txt.gz was a plain-text file with a .gz name)."""
    with open(path, "rb") as fh:
        is_gzip = fh.read(2) == b"\x1f\x8b"
    if is_gzip:
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def save_csv(df: pd.DataFrame, path, index: bool = False) -> None:
    # utf-8-sig so Excel shows non-ASCII protein names correctly
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else round(float(obj), 4)
    return obj


def update_summary(out_dir, step: str, info: dict) -> None:
    path = Path(out_dir) / "run_summary.json"
    data = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    data[step] = _jsonable({**info, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------------------------
# run monitor: progress, status and ETA while the pipeline runs
# --------------------------------------------------------------------------------------------
#
# Every long loop reports "done / total, speed, time left, finish time" in the log, and the run's
# state is kept in OUT_DIR/run_status.txt (and .json): which steps are done, which is running and how
# far it is, and when the whole run should end (from this step's speed and how long the other steps
# took last time). Follow it from a second terminal with:
#     python rice_pipeline.py status          (once)
#     watch -n 30 python rice_pipeline.py status

def _duration(seconds) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "?"
    s = int(round(seconds))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min"
    if s < 86400:
        return f"{s // 3600} h {s % 3600 // 60:02d} min"
    return f"{s // 86400} d {s % 86400 // 3600} h"


def _clock(seconds_from_now) -> str:
    if seconds_from_now is None or not np.isfinite(seconds_from_now):
        return "?"
    t = time.time() + seconds_from_now
    fmt = "%H:%M" if seconds_from_now < 20 * 3600 else "%m-%d %H:%M"
    return time.strftime(fmt, time.localtime(t))


HEARTBEAT_S = 30.0       # while a step runs, the status is refreshed this often (CPU, memory, time)
STALL_S = 20 * 60.0      # a step silent this long is checked: where it is goes to OUT_DIR/stuck_where.txt


def _proc_memory() -> dict:
    """Memory of this process and of the machine (as WSL/Linux sees it, from /proc), in bytes."""
    info = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                info["process"] = int(line.split()[1]) * 1024
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            mem[k.strip()] = int(v.split()[0]) * 1024
        info.update(total=mem.get("MemTotal"), available=mem.get("MemAvailable"),
                    swap_used=max(0, mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)))
    except (OSError, ValueError, IndexError):
        pass
    return info


def _gb(x) -> str:
    return f"{x / 1e9:.1f} GB" if x is not None else "?"


def _stack_dump() -> str:
    """Where every thread of this process is right now, the pipeline's own (main) thread first."""
    import traceback
    frames = sys._current_frames()
    main = threading.main_thread().ident
    names = {t.ident: t.name for t in threading.enumerate()}
    out = []
    for tid in sorted(frames, key=lambda t: t != main):
        out.append(f"--- thread {names.get(tid, tid)}" + (" (the pipeline itself)" if tid == main else ""))
        out.append("".join(traceback.format_stack(frames[tid])))
    return "\n".join(out)


class RunMonitor:
    """The state of the running pipeline, written to OUT_DIR/run_status.txt and run_status.json. A
    background heartbeat refreshes it every HEARTBEAT_S seconds with the CPU and memory in use, and
    when a step has been silent for STALL_S it saves where the code is (stuck_where.txt)."""

    def __init__(self):
        self.out_dir = None
        self.plan, self.state, self.took, self.notes = [], {}, {}, {}
        self.current, self.step_t0, self.progress = None, None, None
        self.started, self.last_write, self.last_line = time.time(), 0.0, ""
        self.previous, self.command = {}, ""
        self.lock = threading.Lock()
        self.health, self.last_news, self.stall_dumped = {}, time.time(), 0.0
        self._cpu_prev, self._beating, self._fault_fh = None, False, None

    def begin(self, out_dir, plan, command) -> None:
        self.out_dir = Path(out_dir)
        self.plan, self.command, self.started = list(plan), command, time.time()
        self.state = {s: "to do" for s in self.plan}
        times_p = self.out_dir / "step_times.json"
        try:
            self.previous = json.loads(times_p.read_text(encoding="utf-8")) if times_p.exists() else {}
        except ValueError:
            self.previous = {}
        try:   # a hard crash (e.g. a native library aborting) leaves its traceback here
            import faulthandler
            self.out_dir.mkdir(parents=True, exist_ok=True)
            if self._fault_fh is not None:
                self._fault_fh.close()
            self._fault_fh = open(self.out_dir / ".crash_traceback.txt", "w", encoding="utf-8")
            faulthandler.enable(file=self._fault_fh)
        except (OSError, ValueError, RuntimeError):
            pass
        self.check_health()
        self.write(force=True)
        if not self._beating:
            self._beating = True
            threading.Thread(target=self._beat, name="status heartbeat", daemon=True).start()

    def _beat(self) -> None:
        while True:
            time.sleep(HEARTBEAT_S)
            try:
                if self.current is not None:
                    self.check_health()
                    self.write(force=True)
            except Exception:   # the heartbeat must never stop the run
                pass

    def check_health(self) -> dict:
        """CPU cores busy since the last check, memory, and whether the running step went silent."""
        now = time.time()
        t = os.times()
        cpu = t.user + t.system
        cores = None
        if self._cpu_prev is not None and now > self._cpu_prev[1]:
            cores = max(0.0, (cpu - self._cpu_prev[0]) / (now - self._cpu_prev[1]))
        self._cpu_prev = (cpu, now)
        mem = _proc_memory()
        quiet = now - self.last_news
        warn = []
        if mem.get("total") and mem.get("available") is not None and mem["available"] < 0.08 * mem["total"]:
            warn.append(f"memory nearly full ({_gb(mem['available'])} free of {_gb(mem['total'])}; swap in use "
                        f"{_gb(mem.get('swap_used'))}): the run may crawl. Give WSL more memory (.wslconfig, "
                        "memory=24GB), see `check`")
        if self.current is not None and quiet >= STALL_S and self.out_dir is not None:
            busy = cores is not None and cores >= 0.2
            where = self.out_dir / "stuck_where.txt"
            warn.append(f"no message from {self.current} for {_duration(quiet)}: "
                        + ("it is still computing (CPU busy)" if busy else "it looks stuck (CPU idle)")
                        + f"; where it is: {where}")
            if now - self.stall_dumped >= STALL_S:
                self.stall_dumped = now
                try:
                    where.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: step {self.current}, no message for "
                                     f"{_duration(quiet)}, CPU {cores or 0:.1f} cores busy, this run uses "
                                     f"{_gb(mem.get('process'))}, {_gb(mem.get('available'))} free of "
                                     f"{_gb(mem.get('total'))}\n\n" + _stack_dump(), encoding="utf-8")
                    print(f"[monitor] WARNING {warn[-1]}", flush=True)
                except OSError:
                    pass
        self.health = {"cpu_cores": cores, "memory": mem, "quiet_seconds": quiet, "warnings": warn,
                       "checked": now}
        return self.health

    def step_start(self, step) -> None:
        self.current, self.step_t0, self.progress = step, time.time(), None
        self.last_news = time.time()
        self.state[step] = "running"
        self.write(force=True)

    def step_end(self, step, outcome, note="") -> None:
        took = time.time() - (self.step_t0 or time.time())
        self.state[step], self.took[step], self.notes[step] = outcome, took, note
        self.current, self.progress = None, None
        if outcome == "done" and self.out_dir is not None:
            self.previous[step] = round(took, 1)
            try:
                (self.out_dir / "step_times.json").write_text(json.dumps(self.previous, indent=2), encoding="utf-8")
            except OSError:
                pass
        self.write(force=True)

    def update(self, done, total, unit, rate, left, note="") -> None:
        self.progress = {"done": done, "total": total, "unit": unit, "rate": rate, "left": left, "note": note}
        self.last_news = time.time()
        self.write()

    def line(self, text) -> None:
        self.last_line = text
        self.last_news = time.time()
        if self.current is not None:
            self.write()

    def eta_run(self):
        """Time left for the whole run: this step's estimate plus the earlier run's times for the steps
        still to do (unknown steps make it a lower bound)."""
        left, unknown = 0.0, []
        if self.current is not None:
            p = self.progress
            if p and p.get("left") is not None:
                left += p["left"]
            elif self.current in self.previous:
                left += max(0.0, self.previous[self.current] - (time.time() - self.step_t0))
            else:
                unknown.append(self.current)
        for s in self.plan:
            if self.state.get(s) == "to do":
                if s in self.previous:
                    left += self.previous[s]
                else:
                    unknown.append(s)
        return left, unknown

    def text(self) -> str:
        now = time.time()
        lines = [f"rice_pipeline {__version__}   status at {time.strftime('%Y-%m-%d %H:%M:%S')}   (process {os.getpid()})",
                 f"command: {self.command}",
                 f"started {time.strftime('%H:%M', time.localtime(self.started))}, running for "
                 f"{_duration(now - self.started)}", "",
                 f"{'step':16s}{'state':10s}{'time':>12s}  progress"]
        for s in self.plan:
            st = self.state.get(s, "to do")
            if st == "running":
                t = _duration(now - self.step_t0)
                p = self.progress
                if p:
                    pct = f" ({100 * p['done'] / p['total']:.0f}%)" if p.get("total") else ""
                    prog = (f"{p['done']:,}" + (f" / {p['total']:,}" if p.get("total") else "") + f" {p['unit']}{pct}"
                            + (f", {_rate(p['rate'], p['unit'])}" if p.get("rate") else "")
                            + (f", about {_duration(p['left'])} left (ETA {_clock(p['left'])})" if p.get("left") is not None
                               else "") + (f"; {p['note']}" if p.get("note") else ""))
                else:
                    prog = self.last_line[:120]
            elif st == "to do":
                t, prog = "", (f"(last run: {_duration(self.previous[s])})" if s in self.previous else "")
            else:
                t, prog = _duration(self.took.get(s)), self.notes.get(s, "")[:120]
            lines.append(f"{s:16s}{st:10s}{t:>12s}  {prog}")
        left, unknown = self.eta_run()
        if any(v in ("running", "to do") for v in self.state.values()):
            lines += ["", f"whole run: about {_duration(left)} left (ETA {_clock(left)})"
                      + (f", not counting {', '.join(unknown)} (no earlier time)" if unknown else "")]
        else:
            failed = [s for s, v in self.state.items() if v in ("failed", "stopped")]
            lines += ["", f"finished after {_duration(now - self.started)}"
                      + (f"; not finished: {', '.join(failed)}" if failed else "")]
        if self.last_line:
            lines.append(f"last message: {self.last_line[:200]}")
        h = self.health
        if h:
            mem = h.get("memory", {})
            lines.append("computer: " + (f"{h['cpu_cores']:.1f} CPU cores busy" if h.get("cpu_cores") is not None
                                         else "CPU use not measured yet")
                         + (f"; this run uses {_gb(mem.get('process'))} of memory, {_gb(mem.get('available'))} free of "
                            f"{_gb(mem.get('total'))}" if mem.get("total") else "")
                         + (f", swap in use {_gb(mem['swap_used'])}" if mem.get("swap_used") else ""))
            lines += [f"WARNING {w}" for w in h.get("warnings", [])]
        return "\n".join(lines) + "\n"

    def write(self, force=False) -> None:
        if self.out_dir is None or (not force and time.time() - self.last_write < 5):
            return
        with self.lock:
            self.last_write = time.time()
            left, unknown = self.eta_run()
            data = {"version": __version__, "pid": os.getpid(), "command": self.command, "started": self.started,
                    "updated": time.time(), "heartbeat_seconds": HEARTBEAT_S, "current_step": self.current,
                    "progress": self.progress, "health": self.health,
                    "steps": {s: {"state": self.state.get(s), "seconds": self.took.get(s),
                                  "note": self.notes.get(s, "")} for s in self.plan},
                    "run_seconds_left": left, "steps_without_estimate": unknown}
            try:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                (self.out_dir / "run_status.json").write_text(json.dumps(_jsonable(data), indent=1), encoding="utf-8")
                (self.out_dir / "run_status.txt").write_text(self.text(), encoding="utf-8")
            except OSError:
                pass


MONITOR = RunMonitor()


def _rate(rate, unit) -> str:
    if not rate:
        return ""
    if rate >= 1:
        return f"{rate:.1f} {unit}/s"
    if rate * 60 >= 1:
        return f"{rate * 60:.1f} {unit}/min"
    return f"{rate * 3600:.1f} {unit}/h"


class Progress:
    """Progress of one long loop: logs 'done / total (%), speed, about X left (ETA hh:mm)' at most every
    `every` seconds (and at the end) and keeps the run status current. Items already done before
    (cached work) count as done but not in the speed. When items differ in cost (long proteins come
    last), `work` gives the cost of all of them (e.g. amino acids) and the time left follows it."""

    def __init__(self, step, total, unit, every=60.0, done=0, work=None, work_done=0.0):
        self.step, self.total, self.unit, self.every = step, int(total), unit, every
        self.t0, self.done0, self.done, self.last = time.time(), int(done), int(done), time.time()
        self.work, self.w0 = (float(work) if work else None), float(work_done)
        self.w = self.w0
        MONITOR.update(self.done, self.total, unit, None, None)

    def update(self, done=None, add=1, note="", force=False, work_done=None) -> None:
        self.done = int(done) if done is not None else self.done + add
        if work_done is not None:
            self.w = float(work_done)
        now = time.time()
        rate = (self.done - self.done0) / (now - self.t0) if now > self.t0 and self.done > self.done0 else None
        if self.work and self.w > self.w0 and now > self.t0:
            left = max(self.work - self.w, 0.0) / ((self.w - self.w0) / (now - self.t0))
        else:
            left = (self.total - self.done) / rate if rate else None
        MONITOR.update(self.done, self.total, self.unit, rate, left, note)
        if force or now - self.last >= self.every or (self.total and self.done >= self.total):
            self.last = now
            pct = f" ({100 * self.done / self.total:.0f}%)" if self.total else ""
            log(self.step, f"  {self.done:,}" + (f" / {self.total:,}" if self.total else "") + f" {self.unit}{pct}"
                           + (f", {_rate(rate, self.unit)}" if rate else "")
                           + (f", about {_duration(left)} left (ETA {_clock(left)})" if left is not None and self.done
                              < self.total else "") + (f"; {note}" if note else ""))


def run_status(args) -> None:
    """Prints OUT_DIR/run_status.txt, and whether the process that wrote it is still running."""
    path = Path(args.out_dir) / "run_status.txt"
    if not path.exists():
        print(f"no run status yet ({path}); it is written while any step runs")
        return
    print(path.read_text(encoding="utf-8"), end="")
    try:
        data = json.loads((Path(args.out_dir) / "run_status.json").read_text(encoding="utf-8"))
        pid, age = int(data.get("pid", 0)), time.time() - float(data.get("updated", 0))
        alive = True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive = False
        except (PermissionError, OSError):
            pass
        if data.get("current_step") and not alive:
            print(f"\nnote: process {pid} is no longer running: the run stopped or crashed during "
                  f"{data['current_step']}. Running the same command again continues where work is cached.")
            crash = Path(args.out_dir) / ".crash_traceback.txt"
            if crash.exists() and crash.stat().st_size > 0:
                print(f"It crashed hard; what it was doing is in {crash}:\n"
                      + crash.read_text(encoding="utf-8", errors="replace")[-1500:])
        elif data.get("current_step"):
            beat = data.get("heartbeat_seconds")
            print(f"\n(updated {_duration(age)} ago; process {pid} is running)")
            if beat and age > 4 * float(beat):
                print(f"WARNING the status has not been refreshed for {_duration(age)} although it is refreshed every "
                      f"{_duration(float(beat))}: the whole process is frozen. Most often memory ran out and the "
                      "computer is swapping: run `free -h` (little 'available', much swap 'used'). Then stop it "
                      f"(kill {pid}), give WSL more memory (.wslconfig: memory=24GB, see `check`) and run again. "
                      "If memory looks fine, a library is stuck: `sudo env \"PATH=$PATH\" py-spy dump --pid "
                      f"{pid}` (pip install py-spy) shows where.")
    except (ValueError, OSError):
        pass


def _join(values) -> str:
    return "; ".join(sorted({str(v) for v in values if pd.notna(v) and str(v) != ""}))


# --------------------------------------------------------------------------------------------
# rice gene IDs and chromosome names
# --------------------------------------------------------------------------------------------

MSU_LOCUS_RE = re.compile(r"\bLOC_Os(?:\d{2}|Un|Sy)g\d{5}\b")       # LOC_Os01g01010
MSU_MODEL_RE = re.compile(r"(LOC_Os(?:\d{2}|Un|Sy)g\d{5})\.\d+")     # LOC_Os01g01010.1
RAP_GENE_RE = re.compile(r"\bOs\d{2}g\d{7}\b")                       # Os01g0100100
RAP_TX_RE = re.compile(r"(Os\d{2})t(\d{7})-\d+")                     # Os01t0100100-01


def gene_level_id(x) -> str:
    """LOC_Os01g01010.1 -> LOC_Os01g01010, Os01t0100100-01 -> Os01g0100100, others unchanged."""
    s = str(x).strip()
    m = MSU_MODEL_RE.fullmatch(s)
    if m:
        return m.group(1)
    m = RAP_TX_RE.fullmatch(s)
    if m:
        return f"{m.group(1)}g{m.group(2)}"
    return s


def id_kind(ids) -> str:
    """'msu', 'rap' or 'other', by majority over (up to) the first 5000 gene-level IDs."""
    sample = [str(i) for i in list(ids)[:5000]]
    if not sample:
        return "other"
    if sum(bool(MSU_LOCUS_RE.fullmatch(s)) for s in sample) >= 0.5 * len(sample):
        return "msu"
    if sum(bool(RAP_GENE_RE.fullmatch(s)) for s in sample) >= 0.5 * len(sample):
        return "rap"
    return "other"


def canon_chrom(name) -> str:
    """Chr1 / chr01 / 1 -> '1'. MSU7 and RAP-DB use the same IRGSP-1.0 assembly but name
    chromosomes differently, so names are matched on the chromosome number."""
    s = str(name).strip()
    m = re.fullmatch(r"(?:chr(?:omosome)?)?[_ ]?0*(\d+)", s, flags=re.IGNORECASE)
    return m.group(1) if m else s.lower()


# --------------------------------------------------------------------------------------------
# step 1: download
# --------------------------------------------------------------------------------------------

UNIPROT_FIELDS = [  # (UniProt API field, its TSV column header, column name used here)
    ("accession", "Entry", "UniProt_accession"),
    ("reviewed", "Reviewed", "Reviewed"),
    ("protein_name", "Protein names", "Protein_name"),
    ("gene_names", "Gene Names", "Gene_names"),
    ("gene_primary", "Gene Names (primary)", "Gene_primary"),
    ("gene_oln", "Gene Names (ordered locus)", "Gene_names_locus"),
    ("gene_orf", "Gene Names (ORF)", "Gene_names_ORF"),
    ("organism_id", "Organism (ID)", "Organism_ID"),
    ("xref_geneid", "GeneID", "GeneID_xref"),
    ("xref_kegg", "KEGG", "KEGG_xref"),
    ("annotation_score", "Annotation", "Annotation_score"),
    ("protein_existence", "Protein existence", "Protein_existence"),
    ("keyword", "Keywords", "Keywords"),
    ("protein_families", "Protein families", "Protein_families"),
    ("go_p", "Gene Ontology (biological process)", "GO_biological_process"),
    ("go_f", "Gene Ontology (molecular function)", "GO_molecular_function"),
    ("go_c", "Gene Ontology (cellular component)", "GO_cellular_component"),
    ("cc_function", "Function [CC]", "Function"),
    ("cc_tissue_specificity", "Tissue specificity", "Tissue_specificity"),
    ("cc_induction", "Induction", "Induction"),
    ("xref_pfam", "Pfam", "Pfam"),
]
UNIPROT_COLUMNS = [col for _, _, col in UNIPROT_FIELDS]
UNIPROT_INFO = ["Reviewed", "Protein_name", "Gene_primary", "Annotation_score", "Organism_ID", "Keywords",
                "Protein_families", "GO_biological_process", "GO_molecular_function", "GO_cellular_component",
                "Function", "Tissue_specificity", "Induction", "Pfam"]

FUNRICE_URL = "https://raw.githubusercontent.com/funRiceGenes/funRiceGenes.github.io/master"
FUNRICE_FILES = {  # argument: (file name in funRiceGenes, other names the same file goes by)
    "fun_genes": ("geneInfo.table.txt", ["geneInfo_fun.txt"]),
    "fun_families": ("famInfo.table.txt", ["genefam_fun.txt"]),
    "fun_keywords": ("geneKeyword.table.txt", ["geneKeywordfun.txt"]),
    "fun_references": ("reference.table.txt", []),
}

JASPAR_URL = ("https://jaspar.elixir.no/download/data/2026/CORE/"
              "JASPAR2026_CORE_plants_non-redundant_pfms_jaspar.txt")
STRING_URL = "https://stringdb-downloads.org/download"
STRING_TAXON, STRING_VERSION = "39947", "12.5"        # Oryza sativa Japonica Group in STRING 12.5
STRING_LINKS = f"protein.links.detailed.v{STRING_VERSION}"
STRING_ALIASES = f"protein.aliases.v{STRING_VERSION}"
STRING_PAGE = "https://string-db.org/cgi/download (choose the organism 'Oryza sativa Japonica')"


def string_url(base: str, kind: str) -> str:
    """e.g. .../protein.links.detailed.v12.5/39947.protein.links.detailed.v12.5.txt.gz"""
    return f"{base.rstrip('/')}/{kind}/{STRING_TAXON}.{kind}.txt.gz"

RAP_NCBI_DEFAULT = "rap_ncbi_biomart.tsv"
BIOMART_QUERY = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE Query>
<Query virtualSchemaName="plants_mart" formatter="TSV" header="0" uniqueRows="1" datasetConfigVersion="0.6" completionStamp="1">
  <Dataset name="osativa_eg_gene" interface="default">
    <Attribute name="ensembl_gene_id"/>
    <Attribute name="entrezgene_id"/>
  </Dataset>
</Query>"""


def http_session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    retry = Retry(total=6, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=None, respect_retry_after_header=True, raise_on_status=False)
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers["User-Agent"] = "rice_pipeline.py (python-requests)"
    return session


def _checked(resp, what: str):
    if resp.status_code >= 400:
        raise PipelineError(f"{what}: HTTP {resp.status_code} from {resp.url}\n  {resp.text[:300]}")
    resp.encoding = "utf-8"  # otherwise requests may decode as Latin-1 and garble protein names
    return resp


def _next_link(headers):
    m = re.search(r'<([^>]+)>\s*;\s*rel="next"', headers.get("Link", ""))
    return m.group(1) if m else None


def download_uniprot(path, query: str, api: str) -> int:
    """Paginated UniProt search as TSV with only the columns the pipeline uses. The cross-references
    come with the search, so the separate ID-mapping job (and its 100,000-ID limit) is not needed."""
    session = http_session()
    params = {"query": query, "format": "tsv", "fields": ",".join(f for f, _, _ in UNIPROT_FIELDS), "size": 500}
    resp = _checked(session.get(f"{api.rstrip('/')}/uniprotkb/search", params=params,
                                timeout=HTTP_TIMEOUT), "UniProt")
    total = int(resp.headers.get("x-total-results", -1))
    if total == 0:
        raise PipelineError(f"UniProt query matched no entries: {query}")
    total_txt = f"{total:,}" if total > 0 else "?"
    log("download", f"UniProt: {total_txt} entries for {query}")
    part = Path(f"{path}.part")
    written, header, pages = 0, None, 0
    prog = Progress("download", max(total, 0), "UniProt entries", every=30)
    with open(part, "w", encoding="utf-8", newline="\n") as out:
        while True:
            for line in resp.text.split("\n"):
                line = line.rstrip("\r")
                if not line.strip():
                    continue
                if header is None:
                    header = line
                    out.write(line + "\n")
                elif line != header:  # every page repeats the header line
                    out.write(line + "\n")
                    written += 1
            pages += 1
            prog.update(done=written)
            url = _next_link(resp.headers)
            if not url:
                break
            resp = _checked(session.get(url, timeout=HTTP_TIMEOUT), "UniProt")
    if total > 0 and written != total:
        raise PipelineError(f"UniProt download stopped at {written:,} of {total:,} rows "
                            f"(partial file kept as {part}). Run the step again.")
    os.replace(part, path)
    return written


BIOMART_ARCHIVE = "https://jun2026-plants.ensembl.org/biomart/martservice"


def download_biomart(path, url: str) -> int:
    session = http_session()
    try:
        resp = _checked(session.post(url, data={"query": BIOMART_QUERY}, timeout=(30, 900)), "Ensembl BioMart")
    except PipelineError as exc:
        if " 404 " in str(exc) or " 405 " in str(exc):
            raise PipelineError(
                f"{exc}\n  Ensembl moved to a new site in 2026 and BioMart left plants.ensembl.org. Try the June 2026 "
                f"archive: --biomart-url {BIOMART_ARCHIVE}\n  or save the table by hand: "
                f"{BIOMART_ARCHIVE.replace('martservice', 'martview')} > Ensembl Plants Genes > Oryza sativa Japonica "
                "Group genes > attributes Gene stable ID + NCBI gene (formerly Entrezgene) ID > Results > export TSV, "
                f"saved in the project folder as {RAP_NCBI_DEFAULT}") from None
        raise
    text = resp.text.strip()
    # BioMart reports errors as normal text with HTTP 200; the completion stamp proves a full reply
    if not text.endswith("[success]"):
        raise PipelineError("Ensembl BioMart sent an incomplete or error reply (the service is "
                            "sometimes overloaded; try again later):\n  " + text[:300])
    pairs = set()
    for line in text[: -len("[success]")].split("\n"):
        parts = line.rstrip("\r").split("\t")
        if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
            pairs.add((parts[0].strip(), parts[1].strip()))
    if not pairs:
        raise PipelineError("Ensembl BioMart returned no RAP -> NCBI GeneID pairs")
    part = Path(f"{path}.part")
    with open(part, "w", encoding="utf-8", newline="\n") as out:
        out.write("RAP_ID\tNCBI_GeneID\n")
        for rap, gid in sorted(pairs):
            out.write(f"{rap}\t{gid}\n")
    os.replace(part, path)
    return len(pairs)


def download_text(url: str, path, what: str) -> int:
    resp = _checked(http_session().get(url, timeout=HTTP_TIMEOUT), what)
    if not resp.text.strip():
        raise PipelineError(f"{what}: empty reply from {url}")
    part = Path(f"{path}.part")
    part.write_text(resp.text, encoding="utf-8")
    os.replace(part, path)
    return resp.text.count("\n")


def download_file(url: str, path, what: str) -> int:
    """A binary file (e.g. .txt.gz) streamed to disk exactly as sent; returns the bytes written."""
    part = Path(f"{path}.part")
    written, last = 0, time.time()
    with http_session().get(url, stream=True, timeout=HTTP_TIMEOUT) as resp:
        if resp.status_code >= 400:
            raise PipelineError(f"{what}: HTTP {resp.status_code} from {url}")
        total = int(resp.headers.get("Content-Length") or 0)
        prog = Progress("download", total // 1_000_000, f"MB of {what}", every=30)
        with open(part, "wb") as out:
            for chunk in resp.raw.stream(1 << 20, decode_content=False):
                out.write(chunk)
                written += len(chunk)
                if time.time() - last > 5:
                    prog.update(done=written // 1_000_000)
                    last = time.time()
    if written == 0 or (total and written != total):
        raise PipelineError(f"{what}: download stopped at {written:,} of {total or '?'} bytes "
                            f"(partial file kept as {part}); run the step again")
    with open(part, "rb") as fh:
        start = fh.read(64).lstrip().lower()
    if start.startswith((b"<!doctype", b"<html")):
        raise PipelineError(f"{what}: {url} sent a web page instead of the data file")
    os.replace(part, path)
    return written


def _missing_uniprot_columns(path) -> list:
    """Columns this version asks UniProt for that an existing download lacks (e.g. Pfam)."""
    with open_text(path) as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
    return [label for _, label, _ in UNIPROT_FIELDS if label not in header]


def _usable_rap_ncbi(skip: str):
    """The first file among the other names tried for the RAP -> NCBI table that really holds pairs."""
    for cand in PATH_ALTERNATIVES["rap_ncbi"]:
        paths = (sorted(Path(".").glob(cand), key=lambda q: (-_year_in(q.name), q.name))
                 if any(ch in cand for ch in "*?[") else [Path(cand)])
        for q in paths:
            if q.is_file() and str(q) != skip and not q.name.endswith(":Zone.Identifier"):
                try:
                    load_rap_ncbi(q)
                    return str(q)
                except PipelineError:
                    continue
    return None


def check_rap_ncbi(args, step: str) -> None:
    """A RAP -> NCBI table found in the project under another name must really hold the pairs (a
    saved web page will not do): otherwise another file that does is used, or, in the download step,
    the table is fetched from Ensembl BioMart. The wrong file is left alone."""
    if "rap_ncbi" not in getattr(args, "auto_found", ()) or not Path(args.rap_ncbi).exists():
        return
    try:
        load_rap_ncbi(args.rap_ncbi)
        return
    except PipelineError:
        pass
    other = _usable_rap_ncbi(args.rap_ncbi)
    if other is None and step != "download":
        return                     # the integrate step then says what is wrong with the file
    log(step, f"WARNING {args.rap_ncbi} (found in the project) holds no RAP -> NCBI GeneID pairs (first line: "
              f"{_first_text(args.rap_ncbi)!r}); "
              + (f"using {other} instead" if other else "the table is downloaded from Ensembl BioMart instead")
              + "; that file is left alone")
    args.rap_ncbi = other or RAP_NCBI_DEFAULT
    if other is None:
        args.auto_found.discard("rap_ncbi")


def run_download(args) -> None:
    check_rap_ncbi(args, "download")
    kegg = args.kegg_api.rstrip("/")
    jobs = [  # (label, path, required, fetch, unit, where to get it by hand)
        ("KEGG gene -> pathway links", args.kegg_links, True,
         lambda p: download_text(f"{kegg}/link/pathway/osa", p, "KEGG"), "rows", ""),
        ("KEGG pathway names", args.kegg_names, False,
         lambda p: download_text(f"{kegg}/list/pathway/osa", p, "KEGG"), "rows", ""),
        ("RAP -> NCBI GeneID (Ensembl BioMart)", args.rap_ncbi, True,
         lambda p: download_biomart(p, args.biomart_url), "rows", ""),
        ("UniProt entries", args.uniprot_tsv, False,
         lambda p: download_uniprot(p, args.uniprot_query, args.uniprot_api), "rows", ""),
    ]
    for arg, (name, _) in FUNRICE_FILES.items():  # only missing ones; your own copies are kept
        jobs.append((f"funRiceGenes {name}", getattr(args, arg), False,
                     lambda p, name=name: download_text(f"{args.funrice_url.rstrip('/')}/{name}", p,
                                                        "funRiceGenes"), "rows", ""))
    jobs += [
        ("JASPAR plant motifs", args.jaspar, False,
         lambda p: download_text(args.jaspar_url, p, "JASPAR"), "lines",
         f"{args.jaspar_url} (or jaspar.elixir.no/downloads: CORE, plants, non-redundant, JASPAR format)"),
        ("STRING rice protein links", args.string_links, False,
         lambda p: download_file(string_url(args.string_url, STRING_LINKS), p, "STRING links"), "bytes",
         f"{STRING_PAGE}: 'protein network data (full network, incl. subscores per channel)'"),
        ("STRING rice protein names", args.string_aliases, False,
         lambda p: download_file(string_url(args.string_url, STRING_ALIASES), p, "STRING aliases"), "bytes",
         f"{STRING_PAGE}: 'aliases for STRING proteins'"),
        ("STRING rice protein sequences", args.string_sequences, False,
         lambda p: download_file(f"{args.string_url.rstrip('/')}/protein.sequences.v{STRING_VERSION}/"
                                 f"{STRING_TAXON}.protein.sequences.v{STRING_VERSION}.fa.gz", p, "STRING sequences"),
         "bytes", f"{STRING_PAGE}: 'protein sequences'"),
    ]
    refresh = set()
    if Path(args.uniprot_tsv).exists():
        lacking = _missing_uniprot_columns(args.uniprot_tsv)
        if lacking:  # an older download: fetch a new copy (it replaces the old one only once complete)
            refresh.add(args.uniprot_tsv)
            log("download", f"{args.uniprot_tsv} lacks the column(s) {', '.join(lacking)} (an older download); "
                            "downloading a new copy")
    summary, failed = {}, []
    for label, path, required, fetch, unit, by_hand in jobs:
        if Path(path).exists() and path not in refresh:
            log("download", f"{label}: using existing {path}")
            summary[label] = f"existing file {path}"
            continue
        log("download", f"{label}: downloading to {path}")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        try:
            n = fetch(path)
        except Exception as exc:  # network failures and bad replies
            msg = f"{label}: {exc}"
            summary[label] = f"failed: {exc}"
            if required:
                failed.append(msg)
            else:
                log("download", f"WARNING {msg}\n  (continuing without it"
                                + (f"; to get it by hand: {by_hand}, saved as {path})" if by_hand else ")"))
            continue
        log("download", f"{label}: saved {n:,} {unit}")
        summary[label] = f"downloaded {n} {unit} to {path}"
    update_summary(args.out_dir, "download", summary)
    if failed:
        raise PipelineError("download failed:\n  " + "\n  ".join(failed))


# --------------------------------------------------------------------------------------------
# step 2: integrate
# --------------------------------------------------------------------------------------------

def load_locus_info(path) -> pd.DataFrame:
    """MSU all.locus_brief_info: one row per locus, taken from its representative model."""
    with open_text(path) as fh:
        df = pd.read_csv(fh, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "locus" not in cols:
        raise PipelineError(f"{path}: expected a 'locus' column, found {list(df.columns)}")

    def col(*names):
        for name in names:
            if name in cols:
                return df[cols[name]].astype(str).str.strip()
        return pd.Series("", index=df.index, dtype=object)

    out = pd.DataFrame({
        "MSU_ID": col("locus").map(gene_level_id),
        "Chrom": col("chr", "chrom", "chromosome"),
        "Start": col("start"),
        "End": col("stop", "end"),
        "Strand": col("ori", "strand", "orientation"),
        "Annotation": col("annotation", "putative_function", "description"),
        "Is_TE": col("is_te", "te", "te_related").str.upper().map({"Y": "yes", "N": "no"}).fillna(""),
        "_rep": col("is_representative").str.upper().eq("Y"),
    })
    out = out[out["MSU_ID"] != ""]
    # keep the representative model's row; loci without one keep their first row instead of vanishing
    out = (out.sort_values("_rep", ascending=False, kind="stable")
              .drop_duplicates("MSU_ID").sort_index().drop(columns="_rep"))
    return out.reset_index(drop=True)


def te_loci(path) -> set:
    return set(load_locus_info(path).query("Is_TE == 'yes'")["MSU_ID"]) if Path(path).exists() else set()


def load_rap_msu(path) -> pd.DataFrame:
    """RAP-DB RAP-MSU table: 'Os01g0100100<TAB>LOC_Os01g01010.1,LOC_Os01g01010.2' -> gene pairs."""
    pairs = set()
    with open_text(path) as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            rap = gene_level_id(parts[0])
            if not RAP_GENE_RE.fullmatch(rap):
                continue
            for model in parts[1].split(","):
                msu = gene_level_id(model)
                if msu and msu.lower() != "none":
                    pairs.add((rap, msu))
    if not pairs:
        raise PipelineError(f"{path}: no RAP -> MSU pairs found (expected lines like "
                            "'Os01g0100100<TAB>LOC_Os01g01010.1,LOC_Os01g01010.2')")
    return pd.DataFrame(sorted(pairs), columns=["RAP_ID", "MSU_ID"])


def _first_text(path, n: int = 80) -> str:
    """The first non-blank line of a text file, shortened: says what a wrong file holds."""
    try:
        with open_text(path) as fh:
            for line in fh:
                if line.strip():
                    t = line.strip()
                    return t[:n] + ("..." if len(t) > n else "")
    except OSError:
        pass
    return ""


def load_rap_ncbi(path) -> pd.DataFrame:
    """RAP -> NCBI GeneID pairs, from the BioMart download, a BioMart export saved by hand (tab or
    comma separated, quoted or not, e.g. "ensembl_gene_id","entrezgene_id") or a RAP-DB conversion
    file. With a header, its gene ID and NCBI gene columns are used; otherwise the first two."""
    pairs = set()
    rap_col, gid_col = 0, 1
    with open_text(path) as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            parts = line.split("\t") if "\t" in line else next(csv.reader([line]), [])
            parts = [x.strip().strip('"').strip() for x in parts]
            if len(parts) < 2:
                continue
            rap = gene_level_id(parts[rap_col]) if rap_col < len(parts) else ""
            if not RAP_GENE_RE.fullmatch(rap):
                low = [x.lower() for x in parts]   # a header line: which columns hold what
                g = [j for j, x in enumerate(low) if "entrez" in x or "ncbi gene" in x or x in ("geneid", "ncbi_geneid")]
                r = [j for j, x in enumerate(low) if x in ("ensembl_gene_id", "gene stable id", "rap_id", "rap-db id")]
                if g:
                    gid_col, rap_col = g[0], (r[0] if r else rap_col)
                continue  # header lines, 'None', ncRNA genes (ENSRNA...)
            if gid_col >= len(parts):
                continue
            for gid in re.split(r"[,;\s]+", parts[gid_col]):
                gid = re.sub(r"\.0$", "", gid.strip())
                if gid.isdigit():
                    pairs.add((rap, gid))
    if not pairs:
        first = _first_text(path)
        page = " - it looks like a saved web page, not the table" if first.startswith("<") else ""
        raise PipelineError(f"{path}: no RAP -> NCBI GeneID pairs found (first line: {first!r}{page}). Expected "
                            "lines like 'Os01g0100100<TAB>4326813'. Move this file out of the project folder and run "
                            f"the download step: it fetches the table from Ensembl BioMart ({RAP_NCBI_DEFAULT})")
    return pd.DataFrame(sorted(pairs), columns=["RAP_ID", "NCBI_GeneID"])


def load_kegg_links(path) -> pd.DataFrame:
    """KEGG link/pathway/osa: 'osa:4326813<TAB>path:osa00010'. KEGG rice gene IDs are NCBI GeneIDs."""
    pairs = set()
    with open_text(path) as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            gene, pathway = parts[0].strip(), parts[1].strip()
            if gene.startswith("path:"):
                gene, pathway = pathway, gene
            gene, pathway = gene.split(":", 1)[-1], pathway.split(":", 1)[-1]
            if gene.isdigit() and pathway:
                pairs.add((gene, pathway))
    if not pairs:
        raise PipelineError(f"{path}: no KEGG gene -> pathway links found")
    return pd.DataFrame(sorted(pairs), columns=["NCBI_GeneID", "Pathway_ID"])


def load_kegg_names(path) -> dict:
    names = {}
    if not path or not Path(path).exists():
        return names
    with open_text(path) as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) == 2:
                pid = parts[0].strip().split(":", 1)[-1]
                names[pid] = re.sub(r"\s+-\s+Oryza sativa.*$", "", parts[1]).strip()
    for pid, name in list(names.items()):   # KEGG's general list uses map00010 for osa00010
        if pid.startswith("map"):
            names.setdefault("osa" + pid[3:], name)
    return names


def load_uniprot(path) -> pd.DataFrame:
    """UniProt TSV, read by column header so files with fewer columns (older downloads) still work."""
    with open_text(path) as fh:
        df = pd.read_csv(fh, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    df = df.rename(columns={label: col for _, label, col in UNIPROT_FIELDS})
    if "Pfam" not in df.columns:  # e.g. 'Cross-reference (Pfam)' in files from the old UniProt site
        pfam = [c for c in df.columns if "pfam" in str(c).lower()]
        if pfam:
            df = df.rename(columns={pfam[0]: "Pfam"})
    if "UniProt_accession" not in df.columns:
        raise PipelineError(f"{path}: not a UniProt table (no 'Entry' column). "
                            "Delete it and run the download step again.")
    missing = [c for c in UNIPROT_COLUMNS if c not in df.columns]
    for c in missing:
        df[c] = ""
    if "Keywords" in missing:
        log("integrate", f"{path} has no keyword, GO or function columns (an older download): "
                         "delete it and run the download step to add them")
    return df[UNIPROT_COLUMNS]


def link_uniprot(up: pd.DataFrame, known_msu: set, rap_msu: pd.DataFrame,
                 rap_ncbi: pd.DataFrame) -> pd.DataFrame:
    """UniProt entry -> MSU locus via MSU locus names, RAP locus names, or NCBI GeneIDs
    (UniProt's GeneID column is mostly empty for rice; its KEGG column carries the GeneID)."""
    rap_to_msu = rap_msu.groupby("RAP_ID")["MSU_ID"].agg(list).to_dict()
    gid_to_rap = rap_ncbi.groupby("NCBI_GeneID")["RAP_ID"].agg(list).to_dict()
    rows = []
    for rec in up.itertuples(index=False):
        names = f"{rec.Gene_names_locus} {rec.Gene_names} {rec.Gene_names_ORF}"
        found: dict[str, set] = {}
        for msu in MSU_LOCUS_RE.findall(names):
            found.setdefault(msu, set()).add("MSU locus name")
        for rap in set(RAP_GENE_RE.findall(names)):
            for msu in rap_to_msu.get(rap, ()):
                found.setdefault(msu, set()).add("RAP locus name")
        gids = set(re.findall(r"osa:(\d+)", rec.KEGG_xref)) | set(re.findall(r"\d+", rec.GeneID_xref))
        for gid in gids:
            for rap in gid_to_rap.get(gid, ()):
                for msu in rap_to_msu.get(rap, ()):
                    found.setdefault(msu, set()).add("NCBI GeneID")
        for msu, how in found.items():
            if msu in known_msu:
                rows.append([rec.UniProt_accession, msu, "; ".join(sorted(how))]
                            + [getattr(rec, c) for c in UNIPROT_INFO])
    cols = ["UniProt_accession", "MSU_ID", "Linked_via"] + UNIPROT_INFO
    return pd.DataFrame(rows, columns=cols).sort_values(["MSU_ID", "UniProt_accession"])


def _read_table(path) -> pd.DataFrame:
    with open_text(path) as fh:  # errors="replace": the online keyword table mixes text encodings
        return pd.read_csv(fh, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)


def _need_columns(df, columns, path) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise PipelineError(f"{path}: expected columns {columns}, missing {missing} (found {list(df.columns)})")


def _funrice_ids(cell, kind: str) -> list:
    """IDs in one funRiceGenes cell, tidied: several per cell ('|'), upper-case RAP IDs
    (OS11G0525200), MSU IDs without 'LOC_', stray spaces. Anything else (typos, 'None') is dropped."""
    out = []
    for token in re.split(r"[|,;/\s]+", str(cell)):
        if kind == "msu":
            m = re.fullmatch(r"(?:LOC_)?Os(\d{2})g(\d{5})", token, flags=re.IGNORECASE)
            if m:
                out.append(f"LOC_Os{m.group(1)}g{m.group(2)}")
        else:
            m = re.fullmatch(r"Os(\d{2})g(\d{7})", token, flags=re.IGNORECASE)
            if m:
                out.append(f"Os{m.group(1)}g{m.group(2)}")
    return out


def funrice_loci(df: pd.DataFrame, rap_to_msu: dict, known: set) -> list:
    """MSU loci of each funRiceGenes row: its MSU IDs, or its RAP IDs translated to MSU when the MSU
    cell is empty or malformed (e.g. 'LOC_Os03gl7350')."""
    loci_per_row = []
    for msu_cell, rap_cell in zip(df["MSU"], df["RAPdb"]):
        loci = [m for m in _funrice_ids(msu_cell, "msu") if m in known]
        if not loci:
            loci = [m for r in _funrice_ids(rap_cell, "rap") for m in rap_to_msu.get(r, ()) if m in known]
        loci_per_row.append(sorted(set(loci)))
    return loci_per_row


def funrice_papers(refs, keywords: pd.DataFrame, symbols: dict):
    """Every gene-paper link: through the keyword rows (gene <-> paper title), and through the paper
    table's Gene column (gene symbols, matched to loci by the funRiceGenes gene table), with the year,
    journal and abstract. Many studied genes have papers but no keywords; their abstracts are what the
    language model reads for them. None when the paper table is not there."""
    if refs is None:
        return None
    abstract = refs["Abstract"] if "Abstract" in refs.columns else pd.Series("", index=refs.index)
    gene_col = refs["Gene"] if "Gene" in refs.columns else pd.Series("", index=refs.index)
    by_title = {t.strip(): (y.strip(), j.strip(), a.strip()) for t, y, j, a in
                zip(refs["Title"], refs["Year"], refs["Journal"], abstract)}
    loci_of = defaultdict(set)
    for locus, syms in symbols.items():
        for sym in syms:
            loci_of[sym.strip().lower()].add(locus)
    links = {}
    for g, title in zip(keywords["MSU_ID"], keywords["Paper_title"]):
        if str(title).strip():
            links.setdefault((g, str(title).strip()), "keywords")
    for title, cell in zip(refs["Title"], gene_col):
        for sym in re.split(r"[|,;]", str(cell)):
            loci = loci_of.get(sym.strip().lower(), set())
            if 0 < len(loci) <= 3:          # a symbol shared by many loci says too little
                for g in loci:
                    links.setdefault((g, title.strip()), "gene symbol")
    rows = []
    for (g, title), how in sorted(links.items()):
        y, j, a = by_title.get(title, ("", "", ""))
        rows.append((g, "; ".join(symbols.get(g, {})), title, y, j, a, how))
    return pd.DataFrame(rows, columns=["MSU_ID", "Symbols", "Paper_title", "Year", "Journal", "Abstract", "Linked_by"])


def integrate_funrice(args, known: set, rap_msu: pd.DataFrame, out: Path) -> dict:
    """funRiceGenes: gene symbols, families and literature keywords for each MSU locus."""
    paths = {arg: getattr(args, arg) for arg in FUNRICE_FILES}
    if not any(Path(paths[a]).exists() for a in ("fun_genes", "fun_families", "fun_keywords")):
        log("integrate", "no funRiceGenes tables found; skipping literature keywords (run `check`)")
        return {}
    rap_to_msu = rap_msu.groupby("RAP_ID")["MSU_ID"].agg(list).to_dict()
    symbols, families, characterised, info = defaultdict(dict), defaultdict(set), set(), {}

    def add_symbols(locus, cell):
        symbols[locus].update(dict.fromkeys(s.strip() for s in str(cell).split("|") if s.strip()))

    if Path(paths["fun_genes"]).exists():
        table = _read_table(paths["fun_genes"])
        _need_columns(table, ["Symbol", "RAPdb", "MSU"], paths["fun_genes"])
        loci = funrice_loci(table, rap_to_msu, known)
        for row_loci, cell in zip(loci, table["Symbol"]):
            for m in row_loci:
                characterised.add(m)
                add_symbols(m, cell)
        info["characterised_gene_rows"] = len(table)
        info["characterised_gene_rows_not_placed"] = sum(not x for x in loci)
    if Path(paths["fun_families"]).exists():
        table = _read_table(paths["fun_families"])
        _need_columns(table, ["Symbol", "RAPdb", "MSU", "Name"], paths["fun_families"])
        loci = funrice_loci(table, rap_to_msu, known)
        for row_loci, cell, family in zip(loci, table["Symbol"], table["Name"]):
            for m in row_loci:
                families[m].add(family.replace("_", " ").strip())
                add_symbols(m, cell)
        info["family_rows"] = len(table)
        info["family_rows_not_placed"] = sum(not x for x in loci)
    papers, refs = {}, None
    if Path(paths["fun_references"]).exists():
        refs = _read_table(paths["fun_references"])
        _need_columns(refs, ["Title", "Year", "Journal"], paths["fun_references"])
        papers = {t.strip(): (y.strip(), j.strip()) for t, y, j in zip(refs["Title"], refs["Year"], refs["Journal"])}
    keyword_rows = []
    if Path(paths["fun_keywords"]).exists():
        table = _read_table(paths["fun_keywords"])
        _need_columns(table, ["Symbol", "RAPdb", "MSU", "Keyword", "Title"], paths["fun_keywords"])
        evidence = table["Evidence"] if "Evidence" in table.columns else pd.Series("", index=table.index)
        loci = funrice_loci(table, rap_to_msu, known)
        for row_loci, sym, keyword, title, ev in zip(loci, table["Symbol"], table["Keyword"],
                                                      table["Title"], evidence):
            year, journal = papers.get(title.strip(), ("", ""))
            for m in row_loci:
                characterised.add(m)
                keyword_rows.append((m, sym.replace("|", "; "), keyword.strip(), title.strip(), year,
                                     journal, ev.strip()))
        info["keyword_rows"] = len(table)
        info["keyword_rows_not_placed"] = sum(not x for x in loci)
    keywords = pd.DataFrame(keyword_rows, columns=["MSU_ID", "Symbols", "Keyword", "Paper_title", "Year",
                                                   "Journal", "Evidence"]).drop_duplicates()
    save_csv(keywords, out / "gene_keywords.csv")
    gene_papers = funrice_papers(refs, keywords, symbols)
    if gene_papers is not None:
        save_csv(gene_papers, out / "gene_papers.csv")
        no_kw = set(gene_papers["MSU_ID"]) - set(keywords["MSU_ID"])
        info.update(gene_paper_links=len(gene_papers), studied_genes_without_keywords=len(no_kw))
        log("integrate", f"funRiceGenes papers: {len(gene_papers):,} gene-paper links ({gene_papers['Paper_title'].nunique():,} "
                         f"papers, {int((gene_papers['Abstract'] != '').sum()):,} links with an abstract) -> "
                         f"{out / 'gene_papers.csv'}; {len(no_kw):,} studied genes have papers but no keywords "
                         "(the llm-labels step reads their abstracts)")
        linked = gene_papers[["MSU_ID", "Paper_title", "Year"]]
    else:
        linked = keywords[["MSU_ID", "Paper_title", "Year"]]

    by_gene = keywords.groupby("MSU_ID")
    kw_list = by_gene["Keyword"].agg(_join).to_dict()
    n_papers = linked.groupby("MSU_ID")["Paper_title"].nunique().to_dict()
    years = pd.to_numeric(linked["Year"], errors="coerce").groupby(linked["MSU_ID"]).agg(["min", "max"])
    span = {g: ("" if pd.isna(lo) else f"{lo:.0f}" if lo == hi else f"{lo:.0f}-{hi:.0f}")
            for g, lo, hi in years.itertuples()}
    genes = sorted(characterised | set(families) | set(symbols))
    summary = pd.DataFrame({
        "MSU_ID": genes,
        "Gene_symbols": ["; ".join(symbols.get(g, {})) for g in genes],
        "Gene_family": ["; ".join(sorted(families.get(g, ()))) for g in genes],
        "Characterized_in_literature": ["yes" if g in characterised else "no" for g in genes],
        "Literature_keywords": [kw_list.get(g, "") for g in genes],
        "N_papers": [n_papers.get(g, 0) for g in genes],
        "Paper_years": [span.get(g, "") for g in genes],
    })
    save_csv(summary, out / "funricegenes_by_gene.csv")
    info.update(characterised_loci=len(characterised), loci_with_family=len(families),
                loci_with_keywords=keywords["MSU_ID"].nunique(), distinct_keywords=keywords["Keyword"].nunique())
    log("integrate", f"funRiceGenes: {len(characterised):,} characterised loci, {len(families):,} in gene "
                     f"families, {info['loci_with_keywords']:,} with literature keywords "
                     f"({info['distinct_keywords']:,} distinct) -> {out / 'gene_keywords.csv'}")
    not_placed = sum(v for k, v in info.items() if k.endswith("not_placed"))
    if not_placed:
        log("integrate", f"  {not_placed:,} funRiceGenes rows have no locus in the Nipponbare MSU annotation "
                         "(e.g. genes cloned from other rice lines, or ID typos) and are left out")
    return info


def run_integrate(args) -> None:
    require_files("integrate", [
        ("MSU locus info", args.locus_info), ("RAP-MSU table", args.rap_msu),
        ("RAP -> NCBI GeneID table (made by the download step)", args.rap_ncbi),
        ("KEGG gene -> pathway links (made by the download step)", args.kegg_links)])
    out = Path(args.out_dir)
    loci = load_locus_info(args.locus_info)
    known = set(loci["MSU_ID"])
    rap_msu_all = load_rap_msu(args.rap_msu)
    rap_msu = rap_msu_all[rap_msu_all["MSU_ID"].isin(known)]
    check_rap_ncbi(args, "integrate")
    rap_ncbi = load_rap_ncbi(args.rap_ncbi)
    kegg = load_kegg_links(args.kegg_links)
    names = load_kegg_names(args.kegg_names)
    if not names:
        log("integrate", f"no pathway names ({args.kegg_names} missing); IDs only")

    idmap = (rap_msu.merge(rap_ncbi, on="RAP_ID", how="left")[["MSU_ID", "RAP_ID", "NCBI_GeneID"]]
             .drop_duplicates().sort_values(["MSU_ID", "RAP_ID", "NCBI_GeneID"], na_position="last"))
    save_csv(idmap, out / "id_map.csv")

    hits = idmap.dropna(subset=["NCBI_GeneID"]).merge(kegg, on="NCBI_GeneID", how="inner")
    pathways = (hits.groupby(["MSU_ID", "Pathway_ID"], as_index=False)
                    .agg(RAP_IDs=("RAP_ID", _join), NCBI_GeneIDs=("NCBI_GeneID", _join)))
    pathways.insert(2, "Pathway_name", pathways["Pathway_ID"].map(names).fillna(""))
    save_csv(pathways, out / "kegg_pathways_by_gene.csv")

    info = {
        "msu_loci": len(loci),
        "loci_with_rap_id": idmap["MSU_ID"].nunique(),
        "loci_with_ncbi_geneid": idmap.dropna(subset=["NCBI_GeneID"])["MSU_ID"].nunique(),
        "loci_in_kegg_pathways": pathways["MSU_ID"].nunique(),
        "gene_pathway_rows": len(pathways),
        "pathways": pathways["Pathway_ID"].nunique(),
        "rap_msu_pairs_not_in_locus_info": len(rap_msu_all) - len(rap_msu),
    }
    log("integrate", f"MSU loci: {info['msu_loci']:,}; with a RAP-DB ID: {info['loci_with_rap_id']:,}; "
                     f"with an NCBI GeneID: {info['loci_with_ncbi_geneid']:,}; "
                     f"in a KEGG pathway: {info['loci_in_kegg_pathways']:,}")
    log("integrate", f"{info['gene_pathway_rows']:,} gene-pathway rows over {info['pathways']} pathways "
                     f"-> {out / 'kegg_pathways_by_gene.csv'}")

    if Path(args.uniprot_tsv).exists():
        up = load_uniprot(args.uniprot_tsv)
        links = link_uniprot(up, known, rap_msu, rap_ncbi)
        save_csv(links, out / "uniprot_by_gene.csv")
        reviewed = links["Reviewed"].str.lower().eq("reviewed")
        info.update(uniprot_entries=len(up), uniprot_entries_linked=links["UniProt_accession"].nunique(),
                    loci_with_uniprot=links["MSU_ID"].nunique(),
                    loci_with_reviewed_uniprot=links.loc[reviewed, "MSU_ID"].nunique())
        log("integrate", f"UniProt: {info['uniprot_entries_linked']:,} of {len(up):,} entries linked to "
                         f"{info['loci_with_uniprot']:,} MSU loci ({info['loci_with_reviewed_uniprot']:,} "
                         f"with a reviewed entry) -> {out / 'uniprot_by_gene.csv'}")
    else:
        log("integrate", f"no UniProt file ({args.uniprot_tsv}); skipping UniProt links")
    info["funricegenes"] = integrate_funrice(args, known, rap_msu, out)
    update_summary(args.out_dir, "integrate", info)


# --------------------------------------------------------------------------------------------
# step 3: bed (gene coordinates and lengths)
# --------------------------------------------------------------------------------------------

def _gff_attr(attrs: str, key: str):
    m = re.search(rf"(?:^|;)\s*{key}=([^;]+)", attrs)
    return unquote(m.group(1).strip()) if m else None


def parse_gff(gff_path):
    """Gene records, plus each gene's length: the union of its exons over all transcripts (what
    read counts scale with), or the gene span when the GFF lists no exons for it."""
    genes, parent_of, exons, dup = {}, {}, [], 0
    with open_text(gff_path) as fh:
        for line in fh:
            if line.startswith("##FASTA"):
                break
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 9:
                continue
            if p[2] == "gene":
                gene_id = _gff_attr(p[8], "ID") or f"unknown_gene_{len(genes)}"
                if gene_id in genes:
                    dup += 1
                    continue
                genes[gene_id] = (p[0], int(p[3]) - 1, int(p[4]), p[6] if p[6] in ("+", "-") else ".")
            elif p[2] == "exon":
                parent = _gff_attr(p[8], "Parent")
                if parent:
                    exons.append((parent.split(","), int(p[3]) - 1, int(p[4])))
            else:  # mRNA and the like: remember which gene each transcript belongs to
                fid, parent = _gff_attr(p[8], "ID"), _gff_attr(p[8], "Parent")
                if fid and parent:
                    parent_of.setdefault(fid, parent.split(",")[0])

    def gene_of(feature_id):
        for _ in range(4):  # exon -> mRNA -> gene
            if feature_id in genes:
                return feature_id
            feature_id = parent_of.get(feature_id)
            if feature_id is None:
                return None
        return None

    intervals = defaultdict(list)
    for parents, s, e in exons:
        for parent in parents:
            g = gene_of(parent)
            if g is not None:
                intervals[g].append((s, e))
    lengths, from_span = {}, 0
    for g, (_, g_start, g_end, _) in genes.items():
        iv = sorted(intervals.get(g, []))
        if not iv:
            lengths[g] = g_end - g_start
            from_span += 1
            continue
        total, cur_s, cur_e = 0, iv[0][0], iv[0][1]
        for s, e in iv[1:]:
            if s > cur_e:
                total += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        lengths[g] = total + cur_e - cur_s
    info = {"genes": len(genes), "duplicate_ids_skipped": dup, "lengths_from_gene_span": from_span}
    return genes, lengths, info


def read_bed(path) -> pd.DataFrame:
    """BED6, or the old 5-column file from parse_gff.py (strand in column 5)."""
    rows = []
    with open_text(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 4:
                continue
            if len(p) >= 6:
                strand = p[5]
            elif len(p) == 5 and p[4] in ("+", "-"):
                strand = p[4]
            else:
                strand = "."
            rows.append((p[0], int(p[1]), int(p[2]), p[3], strand))
    if not rows:
        raise PipelineError(f"{path}: no gene records")
    return pd.DataFrame(rows, columns=["Chrom", "Start0", "End", "Gene_ID", "Strand"])


def read_gene_lengths(path) -> dict:
    if not path or not Path(path).exists():
        return {}
    df = pd.read_csv(path, sep="\t", dtype={"gene_id": str})
    df = df[df["length_bp"] > 0]
    return dict(zip(df["gene_id"], df["length_bp"].astype(float)))


def run_bed(args) -> None:
    if not Path(args.gff).exists():
        if Path(args.bed).exists():
            log("bed", f"no GFF3 at {args.gff}; using existing {args.bed} (no gene lengths for TPM)")
            return
        require_files("bed", [("MSU GFF3", args.gff)])
    genes, lengths, info = parse_gff(args.gff)
    if not genes:
        raise PipelineError(f"{args.gff}: no 'gene' records found")
    for path, header, rows in (
            (args.bed, None, (f"{c}\t{s}\t{e}\t{g}\t0\t{st}" for g, (c, s, e, st) in genes.items())),
            (args.gene_lengths, "gene_id\tlength_bp", (f"{g}\t{n}" for g, n in lengths.items()))):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        part = Path(f"{path}.part")
        with open(part, "w", encoding="utf-8", newline="\n") as out:
            if header:
                out.write(header + "\n")
            for row in rows:
                out.write(row + "\n")
        os.replace(part, path)
    log("bed", f"{info['genes']:,} genes -> {args.bed}; exon lengths -> {args.gene_lengths}"
               + (f" ({info['lengths_from_gene_span']:,} genes had no exons, gene span used)"
                  if info["lengths_from_gene_span"] else "")
               + (f" ({info['duplicate_ids_skipped']} duplicate IDs skipped)" if info["duplicate_ids_skipped"] else ""))
    update_summary(args.out_dir, "bed", info)


# --------------------------------------------------------------------------------------------
# sequence windows (shared by the OGR embeddings and the k-mer baseline)
# --------------------------------------------------------------------------------------------

_COMPLEMENT = str.maketrans("ACGTRYKMSWBDHVNacgtrykmswbdhvn", "TGCAYRMKSWVHDBNtgcayrmkswvhdbn")


def revcomp(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def read_fasta(path) -> dict:
    seqs, name, chunks = {}, None, []
    with open_text(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(chunks).upper()
                name, chunks = line[1:].strip().split()[0], []
            else:
                chunks.append(line.strip())
    if name is not None:
        seqs[name] = "".join(chunks).upper()
    if not seqs:
        raise PipelineError(f"{path}: no FASTA records")
    return seqs


def window_bounds(seq_len: int, start0: int, end: int, strand: str, length: int, center: str):
    """Fixed-length window around the TSS or the gene midpoint, shifted to stay inside the
    chromosome so every window is full length."""
    if center == "tss":
        mid = end - 1 if strand == "-" else start0
    else:
        mid = (start0 + end) // 2
    lo = max(0, min(mid - length // 2, seq_len - length))
    return lo, min(seq_len, lo + length)


def match_chromosomes(bed_chroms, genome_names) -> list:
    """FASTA name for each BED chromosome: exact match, else by chromosome number, else None."""
    names = set(genome_names)
    by_number = {canon_chrom(n): n for n in genome_names}
    return [c if c in names else by_number.get(canon_chrom(c)) for c in bed_chroms]


def gene_windows(genes: pd.DataFrame, chrom_len: dict, length: int, center: str) -> list:
    """(chrom, lo, hi, strand, promoter_start, promoter_end) per gene. Promoter offsets are in the
    window's reading direction (the window is reverse-complemented for '-' strand genes)."""
    out = []
    for chrom, s0, e, strand in zip(genes["Fasta_chrom"], genes["Start0"], genes["End"], genes["Strand"]):
        lo, hi = window_bounds(chrom_len[chrom], s0, e, strand, length, center)
        tss = e - 1 if strand == "-" else s0
        off = (hi - 1) - tss if strand == "-" else tss - lo
        r0 = min(max(0, off - PROMOTER_UP), hi - lo - 1)
        r1 = min(hi - lo, max(r0 + 1, off + PROMOTER_DOWN))
        out.append((chrom, lo, hi, strand, r0, r1))
    return out


_BASE_CODE = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _BASE_CODE[_b] = _i


def _kmer_profile(codes: np.ndarray) -> np.ndarray:
    """Frequencies of all 1- to 4-mers (4 + 16 + 64 + 256 = 340 values)."""
    n = len(codes) - 3
    if n <= 0:
        return np.zeros(340, dtype=np.float32)
    c0, c1, c2, c3 = codes[:n], codes[1:n + 1], codes[2:n + 2], codes[3:n + 3]
    valid = (c0 < 4) & (c1 < 4) & (c2 < 4) & (c3 < 4)
    idx = ((c0.astype(np.int32) * 4 + c1) * 4 + c2) * 4 + c3
    k4 = np.bincount(idx[valid], minlength=256).astype(np.float64)
    k3 = k4.reshape(64, 4).sum(axis=1)
    k2 = k3.reshape(16, 4).sum(axis=1)
    k1 = k2.reshape(4, 4).sum(axis=1)
    total = k4.sum()
    return (np.concatenate([k1, k2, k3, k4]) / (total if total else 1.0)).astype(np.float32)


def kmer_features(genome: dict, windows) -> np.ndarray:
    """Baseline features from the same windows as OGR: k-mer frequencies of the whole window and
    of the promoter region. If OGR cannot beat this, it adds little beyond DNA composition."""
    codes, rows = {}, []
    for chrom, lo, hi, strand, r0, r1 in windows:
        if chrom not in codes:
            codes[chrom] = _BASE_CODE[np.frombuffer(genome[chrom].encode("ascii", "replace"), dtype=np.uint8)]
        w = codes[chrom][lo:hi]
        if strand == "-":
            w = np.where(w < 4, 3 - w, w)[::-1]
        rows.append(np.concatenate([_kmer_profile(w), _kmer_profile(w[r0:r1])]))
    return np.vstack(rows)


# --------------------------------------------------------------------------------------------
# step 4: embed (OGR)
# --------------------------------------------------------------------------------------------

OGR_HF_REPO = "ZhejiangLab/OneGenome-Rice"


def _from_pretrained(auto_cls, name, torch_dtype, **kwargs):
    """Hugging Face model loading; transformers renamed torch_dtype= to dtype= (4.56), so both
    older and newer versions are accepted."""
    try:
        return auto_cls.from_pretrained(name, dtype=torch_dtype, **kwargs)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return auto_cls.from_pretrained(name, torch_dtype=torch_dtype, **kwargs)


class OGREncoder:
    """OneGenome-Rice, loaded as the official examples do (github.com/zhejianglab/OneGenome-Rice):
    Hugging Face AutoModel and AutoTokenizer with trust_remote_code, reading last_hidden_state.
    One vector per window: that layer averaged over the whole window, then over the promoter region
    (so the promoter is not diluted by 32 kb). No separate OGR code file is needed."""

    @staticmethod
    def unavailable(model_dir):
        """Why the model cannot be loaded on this machine, or None. Cheap: imports nothing."""
        for name, what in (("torch", "PyTorch (pip install torch)"),
                           ("transformers", "Hugging Face transformers (pip install transformers)")):
            try:
                found = importlib.util.find_spec(name) is not None
            except (ImportError, ValueError):
                found = False
            if not found:
                return f"the embed step needs {what}"
        if not (Path(model_dir) / "config.json").exists():
            return (f"no OGR model in {model_dir}; download it with: "
                    f"hf download {OGR_HF_REPO} --local-dir {model_dir}")
        return None

    def __init__(self, model_dir, device, dtype, attn):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise MissingDependency(f"the embed step needs PyTorch and transformers ({exc})") from exc
        reason = OGREncoder.unavailable(model_dir)
        if reason:
            raise MissingDependency(reason)
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if dtype == "auto":
            dtype = "bf16" if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
        self.dtype_name = dtype
        torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, padding_side="right")
        self.tokenizer.model_max_length = int(1e9)  # as in the official examples: never cut a window

        # flash attention (what OGR was trained with) when installed, else PyTorch's built-in kernel,
        # else plain attention, whose memory grows with the square of the window length
        if attn == "auto":
            use_flash = (importlib.util.find_spec("flash_attn") is not None
                         and self.device.type == "cuda" and dtype != "fp32")
            choices = (["flash_attention_2"] if use_flash else []) + ["sdpa", "eager"]
        else:
            choices = [attn]
        errors = []
        for impl in choices:
            try:
                model = _from_pretrained(AutoModel, model_dir, torch_dtype, trust_remote_code=True,
                                         attn_implementation=impl)
                break
            except (ValueError, ImportError, NotImplementedError) as exc:
                errors.append(f"{impl}: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")
        else:
            raise PipelineError("could not load the OGR model:\n  " + "\n  ".join(errors))
        self.attn_name = impl
        self.model = model.to(self.device).eval()
        log("embed", f"OGR loaded on {self.device} ({dtype}, {impl} attention)")
        if impl == "eager":
            log("embed", "NOTE plain attention needs much more GPU memory for long windows; "
                         "if CUDA runs out of memory, add --context-length 8192")

    def __call__(self, seqs, regions) -> np.ndarray:
        """regions: (start, end) in bp within each sequence. OGR reads one token per base; regions
        are mapped to tokens proportionally, which stays right if special tokens are added."""
        if len({len(s) for s in seqs}) > 1:  # unequal windows (short chromosomes): one at a time, no padding
            return np.vstack([self([s], [r]) for s, r in zip(seqs, regions)])
        torch = self.torch
        enc = self.tokenizer(list(seqs), return_tensors="pt", truncation=False, padding=False)
        input_ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device) if "attention_mask" in enc else torch.ones_like(input_ids)
        with torch.no_grad():
            out = self.model(input_ids=input_ids, attention_mask=mask)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            hidden = hidden.float()                       # pool in fp32, not bf16
            vectors = []
            for b, (seq, (r0, r1)) in enumerate(zip(seqs, regions)):
                h = hidden[b]
                n_tok, n_bp = h.shape[0], max(1, len(seq))
                t0 = min(n_tok - 1, int(r0 * n_tok / n_bp))
                t1 = max(t0 + 1, min(n_tok, math.ceil(r1 * n_tok / n_bp)))
                vectors.append(torch.cat([h.mean(dim=0), h[t0:t1].mean(dim=0)]))
        return torch.stack(vectors).cpu().numpy()


def _save_done(path: Path, done: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, done)
    os.replace(tmp, path)


def run_embed(args) -> None:
    from numpy.lib.format import open_memmap

    require_files("embed", [("gene BED file (run the bed step)", args.bed), ("genome FASTA", args.genome)])
    emb_dir = Path(args.emb_dir)
    meta_p, ids_p = emb_dir / "meta.json", emb_dir / "gene_ids.txt"
    emb_p, done_p = emb_dir / "embeddings.npy", emb_dir / "done.npy"
    if args.force:
        for p in (meta_p, ids_p, emb_p, done_p):
            p.unlink(missing_ok=True)
    if not (done_p.exists() and np.load(done_p).all()):
        reason = OGREncoder.unavailable(args.model_dir)
        if reason:
            raise MissingDependency(reason)

    genes = read_bed(args.bed)
    if args.skip_te:
        if Path(args.locus_info).exists():
            te = te_loci(args.locus_info)
            genes = genes[~genes["Gene_ID"].isin(te)]
            log("embed", f"--skip-te: leaving out {len(te):,} TE-related loci")
        else:
            log("embed", "WARNING --skip-te needs the MSU locus info file; embedding all genes")
    genes = genes.drop_duplicates("Gene_ID").reset_index(drop=True)

    log("embed", f"reading genome {args.genome}")
    genome = read_fasta(args.genome)
    genes["Fasta_chrom"] = match_chromosomes(genes["Chrom"], list(genome))
    lost = genes["Fasta_chrom"].isna()
    if lost.all():
        raise PipelineError(f"no BED chromosome names match the genome FASTA "
                            f"(BED: {sorted(set(genes['Chrom']))[:5]}; FASTA: {list(genome)[:5]})")
    if lost.any():
        log("embed", f"WARNING {int(lost.sum()):,} genes on chromosomes missing from the genome are "
                     f"skipped: {sorted(set(genes.loc[lost, 'Chrom']))[:5]}")
    genes = genes[~lost].reset_index(drop=True)
    windows = gene_windows(genes, {k: len(v) for k, v in genome.items()}, args.context_length,
                           args.window_center)
    ids = genes["Gene_ID"].tolist()
    n = len(ids)

    settings = {
        "model_dir": Path(args.model_dir).resolve().name,  # name only, so a copied cache still matches
        "context_length": args.context_length,
        "window_center": args.window_center,
        "pooling": f"window mean + promoter mean (-{PROMOTER_UP}..+{PROMOTER_DOWN} bp)",
        "n_genes": n,
        "gene_ids_sha1": hashlib.sha1("\n".join(ids).encode()).hexdigest(),
    }
    emb_dir.mkdir(parents=True, exist_ok=True)
    meta, done = None, None
    if meta_p.exists():
        old = json.loads(meta_p.read_text(encoding="utf-8"))
        old_done = np.load(done_p) if done_p.exists() else None
        changed = [k for k in settings if old.get(k) != settings[k]]
        if not changed:
            meta = old
            usable = old_done is not None and len(old_done) == n and emb_p.exists()
            done = old_done if usable else np.zeros(n, dtype=bool)
        elif old_done is not None and old_done.any():
            words = {"model_dir": "model folder", "context_length": "--context-length",
                     "window_center": "--window-center", "pooling": "pooling (older version of this script)",
                     "n_genes": "gene list (BED file or --skip-te)",
                     "gene_ids_sha1": "gene list (BED file or --skip-te)"}
            what = ", ".join(dict.fromkeys(words[k] for k in changed))
            raise PipelineError(f"the embedding cache in {emb_dir} was made with a different {what}. "
                                "Use another --emb-dir for the new settings, or --force to replace it.")
    if meta is None:  # new cache (or an old one that never got any vectors)
        for p in (emb_p, done_p):
            p.unlink(missing_ok=True)
        meta = dict(settings, dim=None)
        ids_p.write_text("\n".join(ids) + "\n", encoding="utf-8")
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        done = np.zeros(n, dtype=bool)

    todo = np.flatnonzero(~done)
    if len(todo) == 0:
        log("embed", f"all {n:,} genes already embedded in {emb_dir}")
        return
    log("embed", f"{n - len(todo):,} of {n:,} genes already cached; embedding {len(todo):,} "
                 f"({args.context_length:,} bp windows centred on the {args.window_center})")

    encoder = OGREncoder(args.model_dir, args.device, args.dtype, args.attn)
    emb = open_memmap(emb_p, mode="r+") if meta.get("dim") and emb_p.exists() else None
    started = last_save = time.time()
    finished = 0

    def flush():
        if emb is not None:
            emb.flush()
            _save_done(done_p, done)  # only after the vectors are on disk

    prog = Progress("embed", n, "genes", done=int(done.sum()))
    try:
        for b in range(0, len(todo), args.batch_size):
            idx = todo[b:b + args.batch_size]
            seqs, regions = [], []
            for i in idx:
                chrom, lo, hi, strand, r0, r1 = windows[i]
                seq = genome[chrom][lo:hi]
                seqs.append(revcomp(seq) if strand == "-" else seq)
                regions.append((r0, r1))
            vectors = np.asarray(encoder(seqs, regions), dtype=np.float32)
            if emb is None:
                meta["dim"] = int(vectors.shape[1])
                meta["dtype"] = getattr(encoder, "dtype_name", "unknown")
                meta["attention"] = getattr(encoder, "attn_name", "unknown")
                meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                emb = open_memmap(emb_p, mode="w+", dtype=np.float32, shape=(n, meta["dim"]))
            emb[idx] = vectors
            done[idx] = True
            finished += len(idx)
            now = time.time()
            if now - last_save > 120 or finished == len(todo):
                flush()
                last_save = now
            prog.update(done=int(done.sum()))
    finally:
        flush()
    update_summary(args.out_dir, "embed", {**settings, "dim": meta["dim"], "dtype": meta.get("dtype"),
                                           "embedded": int(done.sum())})
    log("embed", f"done: {int(done.sum()):,} genes -> {emb_dir}")


def load_embeddings(emb_dir):
    d = Path(emb_dir)
    paths = [d / "meta.json", d / "gene_ids.txt", d / "embeddings.npy", d / "done.npy"]
    if not all(p.exists() for p in paths):
        raise MissingDependency(f"no OGR embeddings in {d} yet; run the embed step first "
                                "(on a machine with the model and a GPU)")
    meta = json.loads(paths[0].read_text(encoding="utf-8"))
    ids = [line for line in paths[1].read_text(encoding="utf-8").split("\n") if line]
    done = np.load(paths[3])
    if len(ids) != len(done) or not done.any():
        raise MissingDependency(f"the embedding cache in {d} is empty or incomplete; run the embed step")
    if not done.all():
        log("train", f"WARNING only {int(done.sum()):,} of {len(done):,} genes are embedded so far; "
                     "using those (run the embed step again to finish)")
    keep = np.flatnonzero(done)
    emb = np.load(paths[2], mmap_mode="r")
    return [ids[i] for i in keep], np.asarray(emb[keep], dtype=np.float32), meta


# --------------------------------------------------------------------------------------------
# step 5: train
# --------------------------------------------------------------------------------------------

def _norm_key(x) -> str:
    s = str(x).strip()
    return s[:-2] if re.fullmatch(r"\d+\.0", s) else s  # Excel turns 101 into 101.0


def _sniff_sep(path) -> str:
    """Separator of a table from its first line (tab, comma, semicolon or whitespace)."""
    with open_text(path) as fh:
        first = fh.readline()
    for sep in ("\t", ",", ";"):
        if sep in first:
            return sep
    return r"\s+"


def read_metadata(path) -> pd.DataFrame:
    """Experiment sheet as text columns: .xlsx/.xls, or a .csv/.tsv/.txt table."""
    if str(path).lower().endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(path, dtype=object)
    with open_text(path) as fh:
        return pd.read_csv(fh, sep=_sniff_sep(path), dtype=str, keep_default_na=False, engine="python")


def load_expression(path, metadata, transform: str, target_kind: str, rap_msu, lengths=None, step="train"):
    """Expression table -> genes x conditions on a log scale, with gene IDs matching the BED."""
    lengths = lengths or {}
    sep = _sniff_sep(path)
    with open_text(path) as fh:
        df = pd.read_csv(fh, sep=sep, index_col=0, engine="python" if sep == r"\s+" else "c")
    df.index = pd.Index([str(i).strip() for i in df.index])
    df.columns = [_norm_key(c) for c in df.columns]
    info = {"file": str(path), "rows_in_file": len(df)}
    df = df[~df.index.str.startswith("__")]  # HTSeq summary rows (__no_feature, ...) are not genes

    if metadata and Path(metadata).exists():
        meta = read_metadata(metadata)
        lower = {str(c).strip().lower(): c for c in meta.columns}
        if "experiment id" not in lower or "experiment name" not in lower:
            raise PipelineError(f"{metadata}: needs 'Experiment ID' and 'Experiment name' columns; "
                                f"found {list(meta.columns)}")
        names = {}
        for exp_id, exp_name in zip(meta[lower["experiment id"]], meta[lower["experiment name"]]):
            if pd.notna(exp_id):
                names[_norm_key(exp_id)] = str(exp_name).strip() if pd.notna(exp_name) else _norm_key(exp_id)
        cols = [c for c in df.columns if c in names]
        if not cols:
            raise PipelineError("none of the expression table's column headers match the metadata "
                                f"'Experiment ID' values\n  expression columns: {list(df.columns)[:5]}"
                                f"\n  metadata IDs: {list(names)[:5]}")
        labels = {c: names[c] for c in cols}
        info["columns_without_metadata"] = len(df.columns) - len(cols)
    else:
        log(step, f"no metadata file for {Path(path).name}; using its column headers as condition names")
        cols = list(df.columns)
        labels = {c: c for c in cols}

    df = df[cols].apply(pd.to_numeric, errors="coerce")
    df = df.loc[:, df.notna().any()]
    if df.shape[1] == 0:
        raise PipelineError(f"{path}: no numeric expression columns")
    n_rows = len(df)
    df = df.dropna(how="any")
    info["rows_with_missing_values_dropped"] = n_rows - len(df)
    if df.empty:
        raise PipelineError(f"{path}: every row has missing values")
    if 1000 <= len(df) < 45000 and not (df == 0).all(axis=1).any():   # rice has ~56,000 MSU loci
        info["looks_filtered"] = True
        log(step, "NOTE no gene is zero in every experiment, so this table may have been filtered "
                  "to expressed genes. If so, predictions for the missing genes will run high.")

    values = df.to_numpy(dtype=float)
    chosen = transform
    if transform == "auto":
        if values.min() < 0 or values.max() <= 50:
            chosen = "none"                                   # already log-scaled
        elif np.allclose(values, np.round(values)):           # raw read counts
            chosen = "tpm-log1p" if lengths else "cpm-log1p"
            if not lengths:
                log(step, "WARNING raw counts but no gene lengths (run the bed step): using CPM, "
                          "which does not correct for gene length")
        else:
            chosen = "log1p"                                  # TPM / FPKM
    elif chosen != "none" and values.min() < 0:
        raise PipelineError("the expression table has negative values (already log-scaled?); "
                            "use --expr-transform none")
    if chosen == "tpm-log1p" and not lengths:
        raise PipelineError("TPM needs gene lengths: run the bed step (it writes --gene-lengths)")

    gene_ids = df.index.map(gene_level_id)
    if (np.asarray(gene_ids) != np.asarray(df.index)).any():
        before = len(df)
        grouped = df.groupby(np.asarray(gene_ids))
        how = "averaged (values are already log-scaled)" if chosen == "none" else "summed"
        df = grouped.mean() if chosen == "none" else grouped.sum()
        info["transcript_rows"] = f"{before} rows {how} into {len(df)} genes"
        log(step, f"{how.split(' ')[0]} {before:,} transcript rows into {len(df):,} genes")

    source_kind = id_kind(df.index)
    if source_kind != target_kind and {source_kind, target_kind} == {"rap", "msu"}:
        if rap_msu is None:
            raise PipelineError(f"the expression table uses {source_kind.upper()} IDs and the genes use "
                                f"{target_kind.upper()} IDs; the RAP-MSU table (--rap-msu) is needed")
        unique = rap_msu[~rap_msu["RAP_ID"].duplicated(keep=False) & ~rap_msu["MSU_ID"].duplicated(keep=False)]
        mapping = (dict(zip(unique["RAP_ID"], unique["MSU_ID"])) if source_kind == "rap"
                   else dict(zip(unique["MSU_ID"], unique["RAP_ID"])))
        before = len(df)
        df = df[df.index.isin(list(mapping))]
        df.index = pd.Index([mapping[i] for i in df.index])
        info["id_translation"] = f"{source_kind} -> {target_kind}: kept {len(df)} of {before} genes"
        log(step, f"expression IDs translated {source_kind.upper()} -> {target_kind.upper()}: kept "
                  f"{len(df):,} of {before:,} genes (one-to-one matches only)")

    if chosen == "tpm-log1p":  # reads scale with exon length; TPM makes genes comparable
        have = df.index.isin(list(lengths))
        if (~have).any():
            log(step, f"{int((~have).sum()):,} genes have no length in the GFF and are left out")
            info["genes_without_length"] = int((~have).sum())
        df = df[have]
        per_kb = df.div(pd.Series([lengths[g] for g in df.index], index=df.index) / 1000.0, axis=0)
        df = (per_kb / per_kb.sum(axis=0).replace(0, np.nan) * 1e6).fillna(0.0)
    elif chosen == "cpm-log1p":
        df = (df / df.sum(axis=0).replace(0, np.nan) * 1e6).fillna(0.0)
    if chosen in ("log1p", "cpm-log1p", "tpm-log1p"):
        df = np.log1p(df)
    counts = Counter(labels[c] for c in df.columns)
    info["experiment_ids"] = [str(c) for c in df.columns]      # in the same order as the named columns
    df.columns = [f"{labels[c]} [{c}]" if counts[labels[c]] > 1 else labels[c] for c in df.columns]
    info.update(transform=chosen, genes=len(df), conditions=df.shape[1])
    return df, info


def _pearson(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a - a.mean(), b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def _spearman(a, b) -> float:
    return _pearson(pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy())


def evaluate(Y: np.ndarray, P: np.ndarray, conditions):
    per = pd.DataFrame({
        "condition": conditions,
        "n_genes": len(Y),
        "pearson_r": [_pearson(Y[:, j], P[:, j]) for j in range(Y.shape[1])],
        "spearman_rho": [_spearman(Y[:, j], P[:, j]) for j in range(Y.shape[1])],
        "rmse": np.sqrt(((Y - P) ** 2).mean(axis=0)),
    })
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = {
            "heldout_genes": len(Y),
            "gene_mean_level_pearson_r": _pearson(Y.mean(axis=1), P.mean(axis=1)),
            "per_condition_pearson_r_mean": float(np.nanmean(per["pearson_r"])),
            "per_condition_spearman_rho_mean": float(np.nanmean(per["spearman_rho"])),
            "rmse": float(np.sqrt(((Y - P) ** 2).mean())),
        }
    if Y.shape[1] > 1:  # does it get the across-condition pattern, beyond the overall level?
        summary["condition_pattern_pearson_r"] = _pearson(
            (Y - Y.mean(axis=1, keepdims=True)).ravel(), (P - P.mean(axis=1, keepdims=True)).ravel())
    return summary, per


class ExpressionHead:
    """Same shape as the original head (features -> 256 ReLU -> one output per condition), trained
    with early stopping. Inputs and targets are standardised for training."""

    def __init__(self, args):
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        self.mlp = MLPRegressor(hidden_layer_sizes=(args.hidden,), activation="relu", alpha=args.alpha,
                                learning_rate_init=args.lr, batch_size=64, max_iter=args.max_epochs,
                                early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                                random_state=args.seed)
        self.mean = self.sd = None

    def fit(self, X, Y):
        from sklearn.exceptions import ConvergenceWarning
        self.mean = Y.mean(axis=0)
        self.sd = Y.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        self.mlp.batch_size = min(64, len(X))
        target = (Y - self.mean) / self.sd
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.mlp.fit(self.scaler.fit_transform(X), target.ravel() if target.shape[1] == 1 else target)
        return self

    def predict(self, X):
        if len(X) == 0:
            return np.zeros((0, len(self.mean)))
        Z = self.mlp.predict(self.scaler.transform(X)).reshape(len(X), -1)
        return Z * self.sd + self.mean


def _fmt(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def run_train(args) -> None:
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:
        raise MissingDependency("the train step needs scikit-learn (pip install scikit-learn)") from exc
    out = Path(args.out_dir)
    gene_ids, X_ogr, meta = load_embeddings(args.emb_dir)
    require_files("train", [("expression table", args.expression), ("gene BED file", args.bed)])
    bed = read_bed(args.bed).drop_duplicates("Gene_ID").set_index("Gene_ID")
    unknown = [g for g in gene_ids if g not in bed.index]
    if unknown:
        raise PipelineError(f"{len(unknown):,} embedded genes are missing from {args.bed} (e.g. {unknown[:3]}); "
                            "use the BED file the embeddings were made from")
    chrom_of = bed["Chrom"].to_dict()
    te = te_loci(args.locus_info)
    rap_msu = load_rap_msu(args.rap_msu) if Path(args.rap_msu).exists() else None
    expr, expr_info = load_expression(args.expression, args.metadata, args.expr_transform,
                                      id_kind(gene_ids), rap_msu, read_gene_lengths(args.gene_lengths))
    expr_info.pop("experiment_ids", None)
    log("train", f"expression: {expr_info['genes']:,} genes x {expr_info['conditions']} conditions, "
                 f"transform = {expr_info['transform']}")
    (out / "measured_genes.txt").write_text("\n".join(expr.index) + "\n", encoding="utf-8")

    features = {"ogr": X_ogr}
    if Path(args.genome).exists():
        log("train", "computing the k-mer baseline from the same windows")
        genome = read_fasta(args.genome)
        sub = bed.loc[gene_ids].reset_index()
        sub["Fasta_chrom"] = match_chromosomes(sub["Chrom"], list(genome))
        if sub["Fasta_chrom"].isna().any():
            raise PipelineError(f"{args.genome} lacks chromosomes that the embedded genes are on")
        windows = gene_windows(sub, {k: len(v) for k, v in genome.items()}, meta["context_length"],
                               meta["window_center"])
        features["kmer"] = kmer_features(genome, windows)
        del genome
    else:
        log("train", f"WARNING no genome at {args.genome}: no k-mer baseline to compare OGR against")

    position = {g: i for i, g in enumerate(gene_ids)}
    measured = [g for g in expr.index if g in position]
    if len(measured) < 50:
        raise PipelineError(f"only {len(measured)} genes have both an embedding and expression data.\n"
                            f"  expression IDs look like: {list(expr.index[:3])}\n"
                            f"  gene IDs from the BED look like: {gene_ids[:3]}")
    conditions = list(expr.columns)
    rows = [position[g] for g in measured]
    Y = expr.loc[measured].to_numpy(dtype=float)

    held = {canon_chrom(c) for c in args.val_chroms.split(",") if c.strip()}
    is_val = np.array([canon_chrom(chrom_of.get(g, "")) in held for g in measured])
    split = f"genes on held-out chromosomes {args.val_chroms}"
    if is_val.sum() < 20 or (~is_val).sum() < 50:
        is_val = np.random.default_rng(args.seed).random(len(measured)) < 0.1
        split = "random 10% of genes (optimistic: neighbouring genes share sequence)"
        log("train", f"WARNING too few genes on {args.val_chroms}; checking on a {split}")
    val_genes = [g for g, v in zip(measured, is_val) if v]
    val_non_te = np.array([g not in te for g in val_genes])
    subsets = [("all genes", np.ones(len(val_genes), dtype=bool))]
    if val_non_te.sum() >= 20 and (~val_non_te).any():
        subsets.append(("non-TE genes", val_non_te))

    heldout = pd.DataFrame({"gene_id": val_genes, "Chrom": [chrom_of[g] for g in val_genes],
                            "Is_TE": ["yes" if g in te else "no" for g in val_genes],
                            "observed_mean": Y[is_val].mean(axis=1)})
    results, tables = {}, []
    for key, X_all in features.items():
        X = X_all[rows]
        head = ExpressionHead(args).fit(X[~is_val], Y[~is_val])
        P = head.predict(X[is_val])
        results[key] = {"epochs": int(head.mlp.n_iter_)}
        for subset, sel in subsets:
            metrics, per = evaluate(Y[is_val][sel], P[sel], conditions)
            results[key][subset] = metrics
            per.insert(0, "genes", subset)
            per.insert(0, "model", MODEL_LABELS[key])
            tables.append(per)
        heldout[f"predicted_mean_{key}"] = P.mean(axis=1)
    save_csv(pd.concat(tables, ignore_index=True), out / "validation_metrics.csv")
    save_csv(heldout, out / "heldout_predictions.csv")

    log("train", f"held-out check: trained on {int((~is_val).sum()):,} genes, scored on "
                 f"{len(val_genes):,} {split}")
    log("train", f"  {'':30s}{'level r':>9s}{'per-condition r':>17s}{'pattern r':>11s}{'RMSE':>8s}")
    for key, res in results.items():
        for subset, _ in subsets:
            m = res[subset]
            label = MODEL_LABELS[key] + ("" if subset == "all genes" else f" ({subset})")
            log("train", f"  {label:30s}{_fmt(m['gene_mean_level_pearson_r']):>9s}"
                         f"{_fmt(m['per_condition_pearson_r_mean']):>17s}"
                         f"{_fmt(m.get('condition_pattern_pearson_r')):>11s}{_fmt(m['rmse']):>8s}")

    def score(key):
        v = results[key]["all genes"]["per_condition_pearson_r_mean"]
        return v if np.isfinite(v) else -1.0

    if args.predict_with == "best":
        chosen = max(results, key=score)
    else:
        chosen = args.predict_with
        if chosen not in features:
            raise PipelineError("--predict-with kmer needs the genome file for the k-mer baseline")
    if "kmer" in results and score("ogr") - score("kmer") < 0.02:
        log("train", f"NOTE OGR is not clearly better than the k-mer baseline (per-condition r "
                     f"{score('ogr'):.3f} vs {score('kmer'):.3f}): on this data the large model adds "
                     "little beyond DNA composition")
    log("train", f"predictions use the {MODEL_LABELS[chosen]} model"
                 + (" (better on the held-out genes)" if args.predict_with == "best" and len(results) > 1 else ""))

    final = ExpressionHead(args).fit(features[chosen][rows], Y)  # refit on every measured gene
    measured_set = set(expr.index)
    targets = [g for g in gene_ids if g not in measured_set]
    X_t = features[chosen][[position[g] for g in targets]] if targets else features[chosen][:0]
    save_csv(pd.DataFrame(final.predict(X_t), index=pd.Index(targets, name="gene_id"), columns=conditions),
             out / "unannotated_predictions.csv", index=True)
    n_te = sum(g in te for g in targets)
    n_unplaced = sum(not canon_chrom(chrom_of.get(g, "")).isdigit() for g in targets)
    try:  # plain scikit-learn/numpy objects, so the file loads without this script
        import joblib
        joblib.dump({"scaler": final.scaler, "mlp": final.mlp, "target_mean": final.mean,
                     "target_sd": final.sd, "conditions": conditions, "features": MODEL_LABELS[chosen],
                     "transform": expr_info["transform"]}, out / "expression_head.joblib")
    except Exception as exc:  # optional extra; the predictions are already saved
        log("train", f"WARNING could not save expression_head.joblib: {exc}")
    log("train", f"predicted {len(targets):,} genes without expression data ({n_te:,} TE-related, "
                 f"{n_unplaced:,} on unplaced chromosomes) -> {out / 'unannotated_predictions.csv'} "
                 f"(scale: {expr_info['transform']})")
    update_summary(args.out_dir, "train", {
        "expression": expr_info, "validation_split": split, "genes_with_data_and_embedding": len(measured),
        "heldout": {MODEL_LABELS[k]: v for k, v in results.items()},
        "predictions_from": MODEL_LABELS[chosen], "predicted_genes": len(targets),
        "predicted_te_genes": n_te, "predicted_unplaced_genes": n_unplaced})


# --------------------------------------------------------------------------------------------
# step 6: labels (what the literature says the characterised genes do)
# --------------------------------------------------------------------------------------------
#
# The function model learns from genes whose function is known from papers. funRiceGenes gives
# ~700 different keywords; these are grouped into broader categories by the patterns in the
# categories file. A gene with a matching keyword is a known example of the category; a gene that
# was studied for something else is a counter-example. That is "not reported", not "proven not
# involved", so precision measured this way is a lower bound for some genes and the scores are
# best read as a ranking.

ANY_KEYWORD = "(any keyword)"
DEFAULT_CATEGORIES = [  # (category, pattern searched in each lower-case keyword, description)
    ("drought", r"drought|water[- ](loss|deficit|stress|use)|dehydration|osmotic", "drought and water stress"),
    ("salt", r"\bsalt|salin|sodium|alkalin", "salt and alkali stress"),
    ("cold", r"cold|chill|freez|low[- ]temperature", "cold and chilling"),
    ("heat", r"\bheat|high[- ]temperature|thermotoleran", "heat stress"),
    ("submergence", r"submergence|flood|anaerobic|anoxi|hypoxi", "submergence and flooding"),
    ("disease resistance", r"disease|pathogen|immun|defen[cs]e|blast|blight|magnaporthe|pyricularia|\bxoo\b|"
                           r"xanthomonas|rhizoctonia|\br protein|lesion|virus|viral|\brsv\b|smut|chitin",
     "resistance to any pathogen"),
    ("fungal disease", r"blast|magnaporthe|pyricularia|sheath blight|rhizoctonia|smut|fung",
     "blast, sheath blight, false smut"),
    ("bacterial disease", r"bacteri|\bxoo\b|xanthomonas|leaf streak", "bacterial blight and leaf streak"),
    ("insect resistance", r"insect|planthopper|\bbph\b|leafhopper|stem borer|gall midge|herbivor",
     "planthoppers and other insects"),
    ("heading date", r"heading|flowering|photoperiod|florigen|day[- ]length", "flowering time"),
    ("plant height", r"height|dwarf|stature|internode", "plant height and dwarfism"),
    ("tillering", r"tiller|branching|axillary|bud outgrowth", "tillers and shoot branching"),
    ("grain size", r"grain (size|weight|length|width|shape|thickness)|seed (size|weight|length|width)|"
                   r"1000-grain|thousand-grain|kernel", "grain size and weight"),
    ("panicle and grain number", r"panicle|grain number|grains per|spikelet (number|per)|spikelets per|"
                                 r"inflorescence", "panicle architecture and grain number"),
    ("yield", r"yield|biomass|productivity", "yield and biomass"),
    ("grain quality", r"starch|amylo|chalk|quality|\beating|cooking|prolamin|glutelin|storage protein|aroma|"
                      r"fragran|grain protein|endosperm|grain[- ]?filling|seed filling",
     "starch, endosperm and grain quality"),
    ("fertility", r"pollen|anther|tapet|microspor|steril|fertil(e|ity)|stamen|exine|meio|crossover|synap",
     "pollen, anther, meiosis and fertility"),
    ("germination and dormancy", r"germinat|dormanc|sprouting|vivipar|vigou?r|longevity",
     "seed germination, dormancy and vigour"),
    ("root", r"\broots?\b|rhizosphere", "root development"),
    ("leaf shape", r"leaf (development|shape|roll|angle|morpholog|size|width|inclination|blade|length)|lamina|"
                   r"rolled|narrow", "leaf development and shape"),
    ("senescence", r"senescen|stay[- ]green", "leaf senescence"),
    ("chloroplast and photosynthesis", r"chloroplast|photosynth|chlorophyll|photosystem|plastid|albino|chlorina|"
                                       r"virescen|thylakoid|stroma|\bchl\b",
     "chloroplast development and photosynthesis"),
    ("auxin", r"auxin|\biaa\b|indole-3-acetic", "auxin"),
    ("gibberellin", r"gibberell|\bgas?\b", "gibberellin (GA)"),
    ("brassinosteroid", r"brassino|\bbrs?\b", "brassinosteroid (BR)"),
    ("abscisic acid", r"abscisic|\baba\b", "abscisic acid (ABA)"),
    ("jasmonate", r"jasmon|\bja\b|\bmeja\b", "jasmonic acid (JA)"),
    ("salicylic acid", r"salicyl|\bsa\b", "salicylic acid (SA)"),
    ("ethylene", r"ethylene|\bacc\b", "ethylene"),
    ("cytokinin", r"cytokinin|zeatin|\bck\b", "cytokinin"),
    ("nitrogen", r"nitrogen|nitrate|ammonium|\bnue\b|\bn (use|utili[sz]ation|uptake|assimilation)",
     "nitrogen uptake and use"),
    ("phosphate", r"phosphate|phosphorus|\bpi\b", "phosphate uptake and signalling"),
    ("micronutrients", r"\biron\b|\bfe\b|zinc|\bzn\b|copper|\bcu\b|manganese|\bmn\b|boron|potassium|magnesium|"
                       r"silicon", "iron, zinc, potassium and other nutrients"),
    ("toxic metals", r"cadmium|\bcd\b|arsen|alumin|\bal\b|mercury", "cadmium, arsenic, aluminium"),
    ("cell wall", r"cell wall|lignin|cellulose|xylan|secondary wall|pectin|cuticle|cutin|\bwax|suberin|casparian",
     "cell wall, lignin, cuticle"),
    ("oxidative stress", r"reactive oxygen|\bros\b|oxidative|redox|h2o2|hydrogen peroxide|antioxidant",
     "reactive oxygen species"),
    ("sugar", r"sugar|sucrose|glucose|fructose|trehalose|carbohydrate", "sugar transport and metabolism"),
]


DEFAULT_CATEGORY_GO = {  # GO terms a predicted category is reported as (cards step); edit in the file
    "drought": "GO:0009414 response to water deprivation",
    "salt": "GO:0009651 response to salt stress",
    "cold": "GO:0009409 response to cold",
    "heat": "GO:0009408 response to heat",
    "submergence": "GO:0001666 response to hypoxia",
    "disease resistance": "GO:0006952 defense response",
    "fungal disease": "GO:0050832 defense response to fungus",
    "bacterial disease": "GO:0042742 defense response to bacterium",
    "insect resistance": "GO:0002213 defense response to insect",
    "heading date": "GO:0048573 photoperiodism, flowering",
    "tillering": "GO:0010223 secondary shoot formation",
    "grain size": "GO:0080113 regulation of seed growth",
    "panicle and grain number": "GO:0010229 inflorescence development",
    "grain quality": "GO:0019252 starch biosynthetic process",
    "fertility": "GO:0009555 pollen development",
    "germination and dormancy": "GO:0009845 seed germination; GO:0010162 seed dormancy process",
    "root": "GO:0048364 root development",
    "leaf shape": "GO:0048366 leaf development",
    "senescence": "GO:0010150 leaf senescence",
    "chloroplast and photosynthesis": "GO:0009658 chloroplast organization; GO:0015979 photosynthesis",
    "auxin": "GO:0009733 response to auxin",
    "gibberellin": "GO:0009739 response to gibberellin",
    "brassinosteroid": "GO:0009741 response to brassinosteroid",
    "abscisic acid": "GO:0009737 response to abscisic acid",
    "jasmonate": "GO:0009753 response to jasmonic acid",
    "salicylic acid": "GO:0009751 response to salicylic acid",
    "ethylene": "GO:0009723 response to ethylene",
    "cytokinin": "GO:0009735 response to cytokinin",
    "nitrogen": "GO:0010167 response to nitrate",
    "phosphate": "GO:0016036 cellular response to phosphate starvation",
    "micronutrients": "GO:0030001 metal ion transport",
    "toxic metals": "GO:0010038 response to metal ion",
    "cell wall": "GO:0071554 cell wall organization or biogenesis",
    "oxidative stress": "GO:0006979 response to oxidative stress",
    "sugar": "GO:0005975 carbohydrate metabolic process",
}


def load_category_go(path) -> dict:
    """category -> GO terms (4th column of the categories file; may be empty)."""
    go = {}
    if not path or not Path(path).exists():
        return go
    with open_text(path) as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if line.lstrip().startswith("#") or len(parts) < 4 or parts[0].strip().lower() == "category":
                continue
            go[parts[0].strip()] = parts[3].strip()
    return go


def write_default_categories(path) -> None:
    lines = ["# Function categories for the labels and function steps. One per line, TAB-separated:",
             "#   category <TAB> pattern <TAB> description <TAB> GO terms (optional, used in the cards)",
             "# The pattern is a regular expression (Python syntax) looked for in every funRiceGenes",
             "# literature keyword, in lower case. '|' means 'or'; \\b marks the edge of a word, so",
             "# \\bga\\b matches the keyword 'GA' but not 'galactose'. A gene is a known example of a",
             "# category when one of its keywords matches. Edit, add or delete lines, then run the",
             "# labels and function steps again. output/function_unmatched_keywords.csv lists the",
             "# keywords no category catches.",
             "category\tpattern\tdescription\tgo_terms"]
    lines += [f"{name}\t{pattern}\t{desc}\t{DEFAULT_CATEGORY_GO.get(name, '')}" for name, pattern, desc in DEFAULT_CATEGORIES]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_categories(path) -> list:
    """[(name, compiled pattern, pattern, description)]; the file is written with the defaults the
    first time, so it can be edited afterwards."""
    if not Path(path).exists():
        write_default_categories(path)
        log("labels", f"wrote the default function categories to {path} (edit it to change them)")
    cats, seen = [], set()
    with open_text(path) as fh:
        for n, line in enumerate(fh, 1):
            line = line.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0].strip().lower() == "category" and len(parts) > 1 and parts[1].strip().lower() == "pattern":
                continue  # header line
            if len(parts) < 2 or not parts[0].strip() or not parts[1].strip():
                raise PipelineError(f"{path} line {n}: expected 'category<TAB>pattern<TAB>description', got {line!r}")
            name, pattern = parts[0].strip(), parts[1].strip()
            try:
                rx = re.compile(pattern, flags=re.IGNORECASE)
            except re.error as exc:
                raise PipelineError(f"{path} line {n}: the pattern for '{name}' is not valid: {exc}") from exc
            if name in seen:
                raise PipelineError(f"{path} line {n}: category '{name}' is listed twice")
            seen.add(name)
            cats.append((name, rx, pattern, parts[2].strip() if len(parts) > 2 else ""))
    if not cats:
        raise PipelineError(f"{path}: no categories")
    return cats


OLLAMA_HINT = ("start it with: ollama serve (or the Ollama app). If Ollama runs on Windows and this is WSL, "
               "either install Ollama inside WSL (curl -fsSL https://ollama.com/install.sh | sh) or give "
               "--ollama-url http://WINDOWS-IP:11434 (WINDOWS-IP: ip route show default | awk '{print $3}') "
               "after setting OLLAMA_HOST=0.0.0.0 on Windows")


def _ollama_session(args):
    """(requests session, base URL, model name) for the local Ollama server, after checking that it
    answers and has the model; 'auto' = the first installed model that writes text."""
    import requests
    base = args.ollama_url.rstrip("/")
    session = requests.Session()
    try:
        resp = session.get(f"{base}/api/tags", timeout=10)
        resp.raise_for_status()
        models = resp.json().get("models", []) or []
    except (requests.RequestException, ValueError) as exc:
        raise MissingDependency(f"Ollama not reachable at {base} ({type(exc).__name__}); {OLLAMA_HINT}") from exc
    def writes_text(m):   # embedding-only models (nomic-embed-text, ...) cannot answer
        fam = " ".join([str((m.get("details") or {}).get("family", ""))]
                       + [str(f) for f in ((m.get("details") or {}).get("families") or [])]).lower()
        return "embed" not in str(m.get("name", "")).lower() and "bert" not in fam
    installed = [str(m.get("name", "")) for m in models if m.get("name")]
    usable = [str(m["name"]) for m in models if m.get("name") and writes_text(m)]
    model = args.llm_model
    if model == "auto":
        if not usable:
            raise MissingDependency("Ollama is running but has no text model; install one, e.g. ollama pull qwen2.5:7b")
        model = usable[0]
    elif model not in installed and f"{model}:latest" not in installed:
        raise MissingDependency(f"the model {model} is not installed in Ollama (installed: "
                                f"{', '.join(installed) or 'none'}); run: ollama pull {model}")
    return session, base, model


def _ollama_unload(session, base, model) -> None:
    """Frees the GPU memory Ollama keeps for the model (the next steps, e.g. protein-embed, may need it)."""
    try:
        session.post(f"{base}/api/generate", json={"model": model, "keep_alive": 0}, timeout=(5, 60))
    except Exception:
        pass


def _ollama_json_format(session, base, schema):
    """Ollama 0.5 and later can hold the reply to a JSON schema (so only listed category names can
    come back); older versions only to valid JSON."""
    try:
        version = session.get(f"{base}/api/version", timeout=10).json().get("version", "")
        parts = tuple(int(x) for x in re.findall(r"\d+", str(version))[:2])
        return schema if len(parts) == 2 and parts >= (0, 5) else "json"
    except Exception:
        return "json"


LLM_LABEL_RULES = (
    "You label rice genes for a gene-function database. Below are the literature keywords, paper titles and "
    "evidence sentences about ONE gene. Choose every category from the list that these papers show the gene "
    "is involved in, through genetic evidence (mutant, knock-out, knock-down, over-expression, cloning of a "
    "QTL or natural allele, complementation). Expression changes alone are not enough. A gene can be in "
    "several categories, broad and narrow ones. Use only category names exactly as written in the list; "
    "choose none if nothing fits. For each category, copy the words of the text below that show it (a "
    "keyword, or a few words of a title or evidence sentence) exactly as they are written. Also write one "
    "sentence on what the papers found, using only the text given.\n"
    'Reply as JSON only: {"labels": [{"category": "...", "quote": "..."}], "known_function": "..."}\n\n'
    "Categories:\n")
# for genes read from their abstracts (no keywords, or --llm-abstracts all): the same rules, other text
LLM_LABEL_RULES_ABSTRACTS = (LLM_LABEL_RULES
                             .replace("the literature keywords, paper titles and evidence sentences",
                                      "the literature keywords (if any), paper titles, evidence sentences and abstracts")
                             .replace("(a keyword, or a few words of a title or evidence sentence)",
                                      "(a keyword, or a few words of a title, evidence sentence or abstract)"))
LLM_ABSTRACT_CHARS, LLM_ABSTRACT_PAPERS = 1200, 4
LLM_LABEL_TOKENS = 700   # room for the reply; earlier runs used 300, which cut some replies short


def _norm_words(text) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _quote_supported(quote, norm_text, text_words) -> bool:
    """True when the model's quote is really in the gene's papers: word for word, or at least 80% of
    its words (so small slips in copying are forgiven, invented sentences are not)."""
    q = _norm_words(quote)
    if len(q) < 3:
        return False
    if f" {q} " in f" {norm_text} ":
        return True
    words = [w for w in q.split() if len(w) > 2]
    return len(words) >= 2 and sum(w in text_words for w in words) / len(words) >= 0.8


def run_llm_labels(args) -> None:
    """Optional: a local language model (Ollama) reads each studied gene's keywords, paper titles and
    evidence sentences and picks its function categories from the categories file, plus a one-
    sentence summary of what was found. Used only as labels (what the model learns from) and for
    the cards, never as an input of the function model. Cached, so a stopped run continues."""
    if not args.llm_model:
        raise MissingDependency("no --llm-model given (e.g. --llm-model llama3.1:8b, or auto for the first installed "
                                "model); the keyword patterns alone are used")
    import requests
    out = Path(args.out_dir)
    kw_path = out / "gene_keywords.csv"
    if not kw_path.exists():
        raise MissingDependency("no literature keywords yet (output/gene_keywords.csv); run the integrate step")
    kw = pd.read_csv(kw_path, dtype=str, keep_default_na=False)
    for col in ("Symbols", "Keyword", "Paper_title", "Year", "Evidence"):
        if col not in kw.columns:
            kw[col] = ""
    if kw.empty:
        raise MissingDependency("no funRiceGenes keyword could be placed on an MSU locus, so there is nothing to read")
    cats = load_categories(args.categories)
    names = [c[0] for c in cats]
    by_lower = {name.lower(): name for name in names}
    cat_text = "\n".join(f"- {name}: {desc}" if desc else f"- {name}" for name, _, _, desc in cats)
    session, base, model = _ollama_session(args)
    reply_format = _ollama_json_format(session, base, {
        "type": "object", "required": ["labels", "known_function"],
        "properties": {"labels": {"type": "array", "items": {
            "type": "object", "required": ["category", "quote"],
            "properties": {"category": {"type": "string", "enum": names}, "quote": {"type": "string"}}}},
            "known_function": {"type": "string"}}})
    cache_p = Path(args.features_dir) / "llm_labels.jsonl"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_p.exists():
        for line in cache_p.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                cache[rec["key"]] = rec
            except (ValueError, KeyError):
                continue
    kw["_yr"] = pd.to_numeric(kw["Year"], errors="coerce")
    gp = _read_out(out / "gene_papers.csv") if args.llm_abstracts != "none" else None
    abstracts_of, gp_titles, gp_symbols = {}, {}, {}
    if gp is not None and not gp.empty:
        gp["_yr"] = pd.to_numeric(gp["Year"], errors="coerce")
        for gene, grp in gp.sort_values("_yr", ascending=False, na_position="last").groupby("MSU_ID", sort=False):
            abstracts_of[gene] = [(y, a.strip()[:LLM_ABSTRACT_CHARS]) for y, a in zip(grp["Year"], grp["Abstract"])
                                  if a.strip()][:LLM_ABSTRACT_PAPERS]
            gp_titles[gene] = list(dict.fromkeys(t.strip() for t in grp["Paper_title"] if t.strip()))[:6]
            gp_symbols[gene] = grp["Symbols"].iloc[0]

    def abstract_text(gene):
        return "\n".join(f"- ({y or 'year?'}) {a}" for y, a in abstracts_of.get(gene, []))

    work = []   # (gene, symbols, keywords, titles, evidence, abstracts, papers text, prompt, cache key)
    for gene, grp in kw.groupby("MSU_ID"):
        grp = grp.sort_values("_yr", ascending=False, na_position="last")   # newest papers first
        keywords = list(dict.fromkeys(k.strip() for k in grp["Keyword"] if k.strip()))[:40]
        titles = list(dict.fromkeys(t.strip() for t in grp["Paper_title"] if t.strip()))[:6]
        evidence = list(dict.fromkeys(e.strip()[:300] for e in grp["Evidence"] if e.strip()))[:6]
        symbols = grp["Symbols"].iloc[0]
        papers = (f"Gene: {symbols} ({gene})\nKeywords: {', '.join(keywords)}\n"
                  + ("Paper titles:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(titles)) if titles else "")
                  + ("\nEvidence sentences:\n" + "\n".join(f"- {e}" for e in evidence) if evidence else ""))
        abstracts = []
        rules = LLM_LABEL_RULES
        if args.llm_abstracts == "all" and abstracts_of.get(gene):   # re-reads every gene (new prompt)
            abstracts = [a for _, a in abstracts_of[gene]]
            papers += "\nAbstracts:\n" + abstract_text(gene)
            rules = LLM_LABEL_RULES_ABSTRACTS
        prompt = rules + cat_text + "\n\n" + papers
        work.append((gene, symbols, keywords, titles, evidence, abstracts, papers, prompt,
                     hashlib.sha1((model + "\n" + prompt).encode()).hexdigest()))
    have_kw = set(kw["MSU_ID"])
    from_abstracts = 0
    for gene in sorted(g for g in abstracts_of if g not in have_kw and abstracts_of[g]):
        titles = gp_titles.get(gene, [])
        abstracts = [a for _, a in abstracts_of[gene]]
        symbols = gp_symbols.get(gene, "")
        papers = (f"Gene: {symbols} ({gene})\nKeywords: (none)\n"
                  + ("Paper titles:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(titles)) if titles else "")
                  + "\nAbstracts:\n" + abstract_text(gene))
        prompt = LLM_LABEL_RULES_ABSTRACTS + cat_text + "\n\n" + papers
        work.append((gene, symbols, [], titles, [], abstracts, papers, prompt,
                     hashlib.sha1((model + "\n" + prompt).encode()).hexdigest()))
        from_abstracts += 1
    if args.llm_limit > 0:   # a trial run on the first N genes, to check speed and quality first
        work = work[:args.llm_limit]
    def retry(rec):   # a reply that was not valid JSON, cut short with less room than now: asked again once
        return not rec.get("ok", True) and rec.get("num_predict", 300) < LLM_LABEL_TOKENS

    done = sum(w[-1] in cache and not retry(cache[w[-1]]) for w in work)
    log("llm-labels", f"{model} reads the papers of {len(work):,} studied genes ({done:,} already done"
                      + (f"; {from_abstracts:,} have no keywords and are read from their abstracts" if from_abstracts
                         else "") + ")")
    rows, new, started, stopped = [], 0, time.time(), ""
    prog = Progress("llm-labels", len(work), "genes", done=done)
    with open(cache_p, "a", encoding="utf-8") as fh:
        for gene, symbols, keywords, titles, evidence, abstracts, papers, prompt, key in work:
            if key not in cache or retry(cache[key]):
                parsed = None
                for attempt in range(2):
                    try:
                        resp = session.post(f"{base}/api/generate", timeout=(10, 600), json={
                            "model": model, "prompt": prompt if attempt == 0 else prompt + "\n\nReply with JSON only.",
                            "stream": False, "format": reply_format,
                            "options": {"temperature": 0, "num_predict": LLM_LABEL_TOKENS, "num_ctx": 4096}})
                        resp.raise_for_status()
                        text = re.sub(r"<think>.*?</think>", "", str(resp.json().get("response", "")), flags=re.S)
                        text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
                        parsed = json.loads(text)
                        if isinstance(parsed, dict):
                            break
                        parsed = None
                    except ValueError:
                        parsed = None
                    except requests.RequestException as exc:
                        stopped = type(exc).__name__
                        break
                if stopped:
                    break
                ok = parsed is not None
                if not ok:
                    parsed = {}
                items = parsed.get("labels", parsed.get("categories", []))
                items = [items] if isinstance(items, (str, dict)) else items if isinstance(items, list) else []
                norm = _norm_words(" | ".join(keywords + titles + evidence + abstracts))   # not the gene's own name
                words = set(norm.split())
                quotes, unsupported, unlisted = {}, [], []
                for it in items:   # a category counts only when its quote is found in the gene's papers
                    name, quote = ((str(it.get("category", "")).strip(), str(it.get("quote", "")).strip())
                                   if isinstance(it, dict) else (str(it).strip(), ""))
                    canon = by_lower.get(name.lower())
                    if not name:
                        continue
                    if canon is None:
                        unlisted.append(name)
                    elif _quote_supported(quote, norm, words):
                        quotes.setdefault(canon, quote)
                    elif canon not in unsupported:
                        unsupported.append(canon)
                cache[key] = {"key": key, "gene": gene, "categories": sorted(quotes), "quotes": quotes,
                              "unsupported": [c for c in unsupported if c not in quotes], "unlisted": unlisted,
                              "known_function": re.sub(r"\s+", " ", str(parsed.get("known_function", ""))).strip(),
                              "ok": ok, "num_predict": LLM_LABEL_TOKENS}
                fh.write(json.dumps(cache[key]) + "\n")
                fh.flush()
                new += 1
                prog.update(done=done + new)
            rec = cache[key]
            summary = rec["known_function"]
            allowed = papers + "\n" + "; ".join(rec["categories"])   # what the sentence may name
            rows.append({"MSU_ID": gene, "Symbols": symbols, "LLM_categories": "; ".join(rec["categories"]),
                         "Supporting_quotes": " | ".join(f"{c}: {q}" for c, q in rec.get("quotes", {}).items()),
                         "Unsupported_categories": "; ".join(rec.get("unsupported", [])),
                         "Known_function_summary": summary,
                         "Summary_check": _summary_check(summary, allowed, names, "not in its papers") if summary else "",
                         "Unlisted_categories_given": "; ".join(rec.get("unlisted", [])),
                         "Reply_ok": "yes" if rec.get("ok", True) else "no", "Model": model})
    _ollama_unload(session, base, model)
    table = pd.DataFrame(rows, columns=["MSU_ID", "Symbols", "LLM_categories", "Supporting_quotes",
                                        "Unsupported_categories", "Known_function_summary", "Summary_check",
                                        "Unlisted_categories_given", "Reply_ok", "Model"])
    save_csv(table, out / "llm_gene_labels.csv")
    with_cat = int((table["LLM_categories"] != "").sum())
    bad_json = int((table["Reply_ok"] == "no").sum())
    n_unsupported = int((table["Unsupported_categories"] != "").sum())
    unlisted = Counter(u.strip().lower() for txt in table["Unlisted_categories_given"] for u in txt.split("; ") if u.strip())
    flagged = int(table["Summary_check"].str.startswith("mentions").sum())
    log("llm-labels", f"{len(table):,} genes read by {model}: {with_cat:,} got at least one category"
                      + (f"; {bad_json} {'reply was' if bad_json == 1 else 'replies were'} not valid JSON (kept "
                         "their keyword-pattern labels)" if bad_json else "")
                      + f" -> {out / 'llm_gene_labels.csv'}")
    if unlisted:
        log("llm-labels", "names the model gave that are not in the categories file (ignored; add a category to "
                          f"{args.categories} if one is common): "
                          + ", ".join(f"{k} ({v})" for k, v in unlisted.most_common(8)))
    if n_unsupported:
        log("llm-labels", f"{n_unsupported:,} gene{'s' if n_unsupported != 1 else ''} had a category whose quote "
                          "is not in the papers; such categories are not used (Unsupported_categories)")
    if flagged:
        log("llm-labels", f"{flagged:,} {'summary names' if flagged == 1 else 'summaries name'} a category the "
                          "papers do not show (Summary_check)")
    update_summary(args.out_dir, "llm-labels", {"model": model, "genes": len(table), "with_category": with_cat,
                                                "invalid_json": bad_json, "complete": not stopped,
                                                "genes_with_unsupported_categories": n_unsupported,
                                                "summaries_flagged": flagged})
    if stopped:
        raise PipelineError(f"Ollama stopped answering ({stopped}) after {len(table):,} of {len(work):,} genes; the "
                            "genes done so far are saved. Run the llm-labels step again to continue.")
    log("llm-labels", "next: the labels step combines these with the keyword patterns (--label-source)")


def run_labels(args) -> None:
    out = Path(args.out_dir)
    kw_path = out / "gene_keywords.csv"
    if not kw_path.exists():
        raise MissingDependency("no literature keywords yet (output/gene_keywords.csv); run the integrate step "
                                "with the funRiceGenes tables")
    kw = pd.read_csv(kw_path, dtype=str, keep_default_na=False)
    if kw.empty:
        raise MissingDependency("no funRiceGenes keyword could be placed on an MSU locus, so there is nothing "
                                "to learn from")
    cats = load_categories(args.categories)
    names = [c[0] for c in cats]
    kw["kw"] = kw["Keyword"].str.strip().str.lower()
    kw["yr"] = pd.to_numeric(kw["Year"], errors="coerce")
    matches = {k: [name for name, rx, _, _ in cats if rx.search(k)] for k in kw["kw"].unique()}
    hits = (kw[["MSU_ID", "yr"]].assign(cat=kw["kw"].map(matches))
            .explode("cat").dropna(subset=["cat"]))
    first_pos = hits.groupby(["MSU_ID", "cat"])["yr"].min()    # NaN when no matching paper has a year
    first_any = kw.groupby("MSU_ID")["yr"].min()
    genes = sorted(kw["MSU_ID"].unique())
    positive = defaultdict(set)
    for g, c in first_pos.index:
        positive[g].add(c)
    first_pos = first_pos.to_dict()                            # (gene, category) -> year
    funrice = _read_out(out / "funricegenes_by_gene.csv")
    symbols = dict(zip(funrice["MSU_ID"], funrice["Gene_symbols"])) if funrice is not None else {}
    kw_symbols = kw.groupby("MSU_ID")["Symbols"].first().to_dict()
    abstract_only = 0

    # categories a language model found when reading the papers (llm-labels step), if it was run
    source = args.label_source
    llm = _read_out(out / "llm_gene_labels.csv")
    if source == "auto":
        source = "both" if llm is not None else "patterns"
    if source in ("model", "both") and llm is None:
        raise PipelineError(f"--label-source {source} needs output/llm_gene_labels.csv; run the llm-labels step first")
    pattern_pos = {g: set(v) for g, v in positive.items()}
    model_pos = {}
    if llm is not None:
        valid = set(names)
        ok = llm["Reply_ok"] if "Reply_ok" in llm.columns else pd.Series("yes", index=llm.index)
        model_pos = {g: {c for c in txt.split("; ") if c in valid}
                     for g, txt, o in zip(llm["MSU_ID"], llm["LLM_categories"], ok) if o != "no"}
        extra_last = pd.Series(dtype=float)
        if source in ("model", "both"):
            extra = sorted(set(model_pos) - set(genes))    # studied genes without keywords, read from abstracts
            if extra:
                gp = _read_out(out / "gene_papers.csv")
                lo = hi = pd.Series(dtype=float)
                if gp is not None:
                    yr = pd.to_numeric(gp["Year"], errors="coerce")
                    lo, hi = yr.groupby(gp["MSU_ID"]).min(), yr.groupby(gp["MSU_ID"]).max()
                first_any = pd.concat([first_any, lo.reindex(extra)])
                extra_last = hi.reindex(extra)
                genes = sorted(set(genes) | set(extra))
                abstract_only = len(extra)
        unread = len(set(genes) - set(model_pos))
        if unread and source != "patterns":
            log("labels", f"note: {unread:,} of {len(genes):,} studied genes {'has' if unread == 1 else 'have'} no "
                          "language-model reading (not run yet, or the reply was not valid); "
                          f"{'it keeps its' if unread == 1 else 'they keep their'} keyword-pattern labels")
        if source == "model":   # genes the model has not read keep their pattern labels
            positive = defaultdict(set, {g: set(model_pos.get(g, pattern_pos.get(g, set()))) for g in genes})
        elif source == "both":
            positive = defaultdict(set, {g: pattern_pos.get(g, set()) | model_pos.get(g, set()) for g in genes})
        last_any = pd.concat([kw.groupby("MSU_ID")["yr"].max(), extra_last])
        for g in genes:   # a category only the model found is dated by the gene's latest paper: cautious
            for c in positive[g]:                              # for the "later papers" test
                if (g, c) not in first_pos:
                    first_pos[(g, c)] = last_any.get(g)
        first_pos = {k: v for k, v in first_pos.items() if k[1] in positive[k[0]]}
        report = []
        for c in names:
            p_set = {g for g in genes if c in pattern_pos.get(g, ())}
            m_set = {g for g in genes if c in model_pos.get(g, ())}
            report.append({"Category": c, "Keyword_patterns": len(p_set), "Language_model": len(m_set),
                           "Both": len(p_set & m_set), "Patterns_only": len(p_set - m_set),
                           "Model_only": len(m_set - p_set),
                           "Agreement": round(len(p_set & m_set) / max(1, len(p_set | m_set)), 3),
                           "Model_only_examples": "; ".join(f"{(symbols.get(g) or kw_symbols.get(g) or g).split(';')[0]} "
                                                            f"({g})" for g in sorted(m_set - p_set)[:8]),
                           "Patterns_only_examples": "; ".join(f"{(symbols.get(g) or kw_symbols.get(g) or g).split(';')[0]} "
                                                               f"({g})" for g in sorted(p_set - m_set)[:8])})
        report = pd.DataFrame(report)
        save_csv(report, out / "label_agreement.csv")
        both_n, p_n, m_n = int(report["Both"].sum()), int(report["Keyword_patterns"].sum()), int(report["Language_model"].sum())
        log("labels", f"labels from: {source} (keyword patterns {p_n:,}, language model {m_n:,}, both {both_n:,} "
                      f"gene-category pairs) -> {out / 'label_agreement.csv'}")
    n_kw = kw.groupby("MSU_ID")["kw"].nunique()
    table = pd.DataFrame({
        "MSU_ID": genes,
        "Symbols": [symbols.get(g) or kw_symbols.get(g, "") for g in genes],
        "First_paper_year": ["" if pd.isna(first_any.get(g)) else f"{first_any[g]:.0f}" for g in genes],
        "N_keywords": [int(n_kw.get(g, 0)) for g in genes],
        "Categories": ["; ".join(c for c in names if c in positive[g]) for g in genes],
        "Found_only_by_language_model": ["; ".join(c for c in names if c in positive[g] and c not in pattern_pos.get(g, ()))
                                         for g in genes],
    })
    for c in names:
        table[c] = [int(c in positive[g]) for g in genes]
    save_csv(table, out / "function_labels.csv")
    years = ([(g, ANY_KEYWORD, first_any.get(g)) for g in genes]
             + [(g, c, y) for (g, c), y in first_pos.items()])
    save_csv(pd.DataFrame([(g, c, "" if pd.isna(y) else f"{y:.0f}") for g, c, y in years],
                          columns=["MSU_ID", "Category", "First_year"]), out / "function_label_years.csv")
    n_pos = {c: int(table[c].sum()) for c in names}
    go = load_category_go(args.categories)
    summary = pd.DataFrame({
        "Category": names, "Description": [c[3] for c in cats], "Pattern": [c[2] for c in cats],
        "GO_terms": [go.get(c, "") for c in names],
        "Known_genes": [n_pos[c] for c in names],
        "Other_characterised_genes": [len(genes) - n_pos[c] for c in names],
        "Modelled": ["yes" if n_pos[c] >= args.min_positives else f"no (fewer than {args.min_positives} known)"
                     for c in names]})
    save_csv(summary, out / "function_categories.csv")
    unmatched = (kw[kw["kw"].map(lambda k: not matches[k])].groupby("kw")["MSU_ID"].nunique()
                 .sort_values(ascending=False).rename("Genes").rename_axis("Keyword").reset_index())
    save_csv(unmatched, out / "function_unmatched_keywords.csv")

    modelled = [c for c in names if n_pos[c] >= args.min_positives]
    with_cat = int((table["Categories"] != "").sum())
    log("labels", f"{len(genes):,} characterised genes"
                  + (f" ({len(genes) - abstract_only:,} with keywords, {abstract_only:,} read from their abstracts only)"
                     if abstract_only else " with keywords")
                  + f"; {with_cat:,} fall in at least one of {len(names)} categories -> {out / 'function_labels.csv'}")
    log("labels", f"{len(modelled)} categories have at least {args.min_positives} known genes and will be "
                  "modelled" + (": " + ", ".join(f"{c} ({n_pos[c]})" for c in modelled) if modelled else ""))
    if len(unmatched):
        log("labels", "most common keywords in no category (see function_unmatched_keywords.csv): "
                      + ", ".join(f"{k} ({n})" for k, n in unmatched.head(8).itertuples(index=False)))
    dated = first_any.notna().mean() if len(first_any) else 0
    update_summary(args.out_dir, "labels", {
        "characterised_genes": len(genes), "genes_in_a_category": with_cat, "categories": len(names),
        "modelled_categories": modelled, "known_genes_per_category": n_pos,
        "share_of_genes_with_a_dated_paper": round(float(dated), 3), "categories_file": str(args.categories),
        "label_source": source})
    write_label_list(args)


LABEL_FOUND_BY = ["both", "keyword patterns only", "language model only", "language model: quote not in the papers"]


def write_label_list(args) -> pd.DataFrame:
    """The full list behind label_agreement.csv: one row per gene and category, saying who found it
    (keyword patterns, the language model, both; or the model with a quote not in the papers, which
    is not used), whether it is used as a label, the keywords that matched, the model's quote and its
    sentence on the gene. Reads the labels step's outputs only, so it can be run at any time
    (python rice_pipeline.py label-list) -> OUT_DIR/label_agreement_genes.csv."""
    out = Path(args.out_dir)
    kw, labels = _read_out(out / "gene_keywords.csv"), _read_out(out / "function_labels.csv")
    if kw is None or labels is None:
        raise MissingDependency("no labels yet (output/function_labels.csv); run the labels step first")
    llm = _read_out(out / "llm_gene_labels.csv")
    cats = load_categories(args.categories)
    names = [c[0] for c in cats]
    kw["kw"] = kw["Keyword"].str.strip().str.lower()
    matches = {k: [name for name, rx, _, _ in cats if rx.search(k)] for k in kw["kw"].unique()}
    by_pattern = defaultdict(list)
    for g, raw, k in zip(kw["MSU_ID"], kw["Keyword"], kw["kw"]):
        for c in matches.get(k, ()):
            if raw.strip() not in by_pattern[(g, c)]:
                by_pattern[(g, c)].append(raw.strip())
    by_model, quotes, invented, summary = set(), {}, set(), {}
    if llm is not None:
        for row in llm.to_dict("records"):
            g = row["MSU_ID"]
            if row.get("Reply_ok", "yes") != "no":
                by_model |= {(g, c) for c in str(row.get("LLM_categories", "")).split("; ") if c}
            for part in str(row.get("Supporting_quotes", "")).split(" | "):
                if ": " in part:
                    c, q = part.split(": ", 1)
                    quotes[(g, c.strip())] = q.strip()
            invented |= {(g, c) for c in str(row.get("Unsupported_categories", "")).split("; ") if c}
            summary[g] = row.get("Known_function_summary", "")
    used = {(g, c) for g, cs in zip(labels["MSU_ID"], labels["Categories"]) for c in str(cs).split("; ") if c}
    symbol = {g: str(s_).split(";")[0].strip() for g, s_ in zip(labels["MSU_ID"], labels["Symbols"])}
    have_kw, rank = set(kw["MSU_ID"]), {c: i for i, c in enumerate(names)}
    rows = []
    for g, c in set(by_pattern) | by_model | invented | used:
        if c not in rank:
            continue
        p_, m_ = (g, c) in by_pattern, (g, c) in by_model
        found = ("both" if p_ and m_ else "keyword patterns only" if p_ else "language model only" if m_
                 else "language model: quote not in the papers" if (g, c) in invented else "")
        if not found:
            continue
        rows.append({"Category": c, "MSU_ID": g, "Symbol": symbol.get(g, ""), "Found_by": found,
                     "Used_as_label": "yes" if (g, c) in used else "no",
                     "Keywords_matched": "; ".join(by_pattern.get((g, c), [])[:8]),
                     "Model_quote": quotes.get((g, c), ""),
                     "Model_quote_check": ("not in its papers" if (g, c) in invented else
                                           "found in its papers" if (g, c) in quotes else ""),
                     "Model_summary": summary.get(g, ""),
                     "Papers_read": "keywords, titles, evidence" if g in have_kw else "abstracts"})
    order = {f: i for i, f in enumerate(LABEL_FOUND_BY)}
    table = pd.DataFrame(rows, columns=["Category", "MSU_ID", "Symbol", "Found_by", "Used_as_label",
                                        "Keywords_matched", "Model_quote", "Model_quote_check", "Model_summary",
                                        "Papers_read"])
    if len(table):
        table = table.iloc[sorted(range(len(table)), key=lambda i: (rank[table.iat[i, 0]], order[table.iat[i, 3]],
                                                                    table.iat[i, 1]))]
    save_csv(table, out / "label_agreement_genes.csv")
    counts = table["Found_by"].value_counts().to_dict() if len(table) else {}
    log("labels", f"every gene-category label with who found it ({', '.join(f'{k} {v:,}' for k, v in counts.items())}) "
                  f"-> {out / 'label_agreement_genes.csv'}")
    return table


def run_label_list(args) -> None:
    write_label_list(args)


# --------------------------------------------------------------------------------------------
# step 7: motifs (transcription-factor binding sites in each promoter, JASPAR)
# --------------------------------------------------------------------------------------------
#
# A motif is a table of how often each base occurs at each position of the sites a transcription
# factor binds. Each promoter window is scored against every motif on both strands, the way FIMO
# does it: log-odds against the promoters' own base composition, and a site counted when its
# score is as rare as p <= 1e-4 in random sequence. That cut-off is computed exactly from each
# motif's score distribution, so long and short motifs are judged by the same standard.

SCORE_SCALE = 100          # motif scores are kept as integers, in hundredths of a bit
_NEG_SCORE = -10 ** 6      # score of an N: a window containing an N is never a site
_IDX4 = np.indices((5, 5, 5, 5)).reshape(4, -1)


def _read_jaspar(text) -> list:
    blocks, cur = [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            cur = [line[1:].strip(), []]
            blocks.append(cur)
        elif line and cur is not None:
            body = line.split("[", 1)[1] if "[" in line else re.sub(r"^[ACGTacgt]\s+", "", line)
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", body)
            if nums:
                cur[1].append([float(x) for x in nums])
    out = []
    for head, rows in blocks:
        if len(rows) == 4 and len({len(r) for r in rows}) == 1:
            parts = head.split(None, 1)
            out.append((parts[0], parts[1].strip() if len(parts) > 1 else parts[0], np.array(rows).T))
    return out


def _read_meme(text) -> list:
    out = []
    for block in re.split(r"^MOTIF[ \t]+", text, flags=re.M)[1:]:
        head = block.split("\n", 1)[0].split()
        m = re.search(r"letter-probability matrix:([^\n]*)\n", block)
        if not head or not m:
            continue
        width = re.search(r"\bw=\s*(\d+)", m.group(1))
        nsites = re.search(r"\bnsites=\s*([\d.eE+]+)", m.group(1))
        rows = []
        for line in block[m.end():].split("\n"):
            parts = line.split()
            if len(parts) != 4:
                if rows:
                    break
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                break
            if width and len(rows) == int(width.group(1)):
                break
        if rows:
            n = float(nsites.group(1)) if nsites else 20.0
            out.append((head[0], head[1] if len(head) > 1 else head[0], np.array(rows) * max(n, 1.0)))
    return out


def _read_transfac(text) -> list:
    out = []
    for block in re.split(r"^//\s*$", text, flags=re.M):
        po = re.search(r"^P[O0]\s+(.+)$", block, flags=re.M)
        if not po:
            continue
        order = [b.upper() for b in po.group(1).split()][:4]
        if sorted(order) != ["A", "C", "G", "T"]:
            continue
        rows = []
        for line in block[po.end():].split("\n"):
            parts = line.split()
            if len(parts) >= 5 and parts[0].isdigit():
                rows.append([float(x) for x in parts[1:5]])
            elif rows and parts[:1] == ["XX"]:
                break
        if not rows:
            continue
        ac = re.search(r"^AC\s+(\S+)", block, flags=re.M)
        name = re.search(r"^ID\s+(.+?)\s*$", block, flags=re.M)
        mid = ac.group(1) if ac else (name.group(1) if name else f"motif{len(out) + 1}")
        out.append((mid, name.group(1) if name else mid, np.array(rows)[:, [order.index(b) for b in "ACGT"]]))
    return out


def _parse_motif_text(text) -> list:
    if re.search(r"^MOTIF\s", text, flags=re.M) and "letter-probability matrix" in text:
        return _read_meme(text)
    if re.search(r"^P[O0]\s", text, flags=re.M):
        return _read_transfac(text)
    return _read_jaspar(text)


def read_motifs(path) -> list:
    """[(motif ID, factor name, counts: width x 4 in A,C,G,T order)] from a JASPAR, MEME or TRANSFAC
    file (gzipped or not), or a .zip / .tar.gz holding one motif per file (JASPAR's 'individual
    PFMs' download, PlantTFDB's individual motifs)."""
    texts = []
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            for member in sorted(zf.infolist(), key=lambda i: i.filename):
                if not member.is_dir() and member.file_size > 0 and not member.filename.startswith("__MACOSX"):
                    texts.append(zf.read(member).decode("utf-8", errors="replace"))
    elif tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as tf:
            for member in sorted((m for m in tf if m.isfile() and m.size > 0), key=lambda m: m.name):
                fh = tf.extractfile(member)
                if fh is not None:
                    texts.append(fh.read().decode("utf-8", errors="replace"))
    else:
        with open_text(path) as fh:
            texts.append(fh.read())
    good, seen = [], set()
    for text in texts:
        for i, n, m in _parse_motif_text(text):
            if (m.ndim == 2 and m.shape[1] == 4 and len(m) >= 4 and np.isfinite(m).all() and (m >= 0).all()
                    and (m.sum(axis=1) > 0).all() and i not in seen):
                seen.add(i)
                good.append((i, n, m))
    if not good:
        raise PipelineError(f"{path}: no motifs found (expected a JASPAR, MEME or TRANSFAC motif file, or a "
                            ".zip/.tar.gz of them)")
    return good


def read_tf_motif_info(path) -> tuple:
    """PlantTFDB 'TF binding motifs information' table -> ({matrix ID: [TF genes]}, {TF gene: family})."""
    by_matrix, family = defaultdict(list), {}
    if not path or not Path(path).exists():
        return by_matrix, family
    with open_text(path) as fh:
        table = pd.read_csv(fh, sep="\t", dtype=str, keep_default_na=False)
    cols = {str(c).strip().lower(): c for c in table.columns}
    gene_c, fam_c, mat_c = cols.get("gene_id"), cols.get("family"), cols.get("matrix_id")
    if gene_c is None:
        raise PipelineError(f"{path}: expected a 'Gene_id' column (PlantTFDB motif information table)")
    for _, row in table.iterrows():
        gene = gene_level_id(row[gene_c])
        if fam_c:
            family[gene] = row[fam_c].strip()
        if mat_c and row[mat_c].strip():
            by_matrix[row[mat_c].strip()].append(gene)
    return by_matrix, family


def motif_scores(counts, bg, pseudocount: float = 0.8) -> np.ndarray:
    """Integer log-odds scores (hundredths of a bit) per position and base, width x 4."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=1, keepdims=True)
    if np.allclose(total, 1.0, atol=0.02):   # frequencies rather than counts: treat as 20 sites
        counts, total = counts * 20, total * 20
    probs = (counts + pseudocount * bg) / (total + pseudocount)
    return np.round(np.log2(probs / bg) * SCORE_SCALE).astype(np.int64)


def score_threshold(S: np.ndarray, bg, pvalue: float):
    """Lowest score t with P(score >= t) <= pvalue in random sequence with base frequencies bg, and
    that P, from the exact distribution of the motif's scores (as FIMO and MOODS compute it). A
    motif so short or vague that even a perfect match is commoner than pvalue gets a cut-off above
    its best score (no sites, as in FIMO) and the P of a perfect match."""
    dist, offset = np.ones(1), 0
    for row in S:
        lo, hi = int(row.min()), int(row.max())
        new = np.zeros(len(dist) + hi - lo)
        for b in range(4):
            shift = int(row[b]) - lo
            new[shift:shift + len(dist)] += dist * bg[b]
        dist, offset = new, offset + lo
    tail = np.cumsum(dist[::-1])[::-1]               # tail[i] = P(score >= offset + i)
    ok = np.flatnonzero(tail <= pvalue)
    if not len(ok):
        return offset + len(dist), float(tail[-1])
    return offset + int(ok[0]), float(tail[ok[0]])


def _block_tables(S: np.ndarray) -> np.ndarray:
    """Score look-up tables, one per 4 motif positions, indexed by the 4 bases found there: scanning
    then takes one look-up per 4 bases instead of one per base."""
    w = len(S)
    nb = -(-w // 4)
    S5 = np.zeros((nb * 4, 5), dtype=np.int64)   # positions past the motif's end score 0 for anything
    S5[:w, :4] = S
    S5[:w, 4] = _NEG_SCORE
    return np.stack([S5[4 * b, _IDX4[0]] + S5[4 * b + 1, _IDX4[1]] + S5[4 * b + 2, _IDX4[2]]
                     + S5[4 * b + 3, _IDX4[3]] for b in range(nb)]).astype(np.int32)


def _kmer4(codes: np.ndarray) -> np.ndarray:
    c = codes.astype(np.int16)
    return ((c[:-3] * 5 + c[1:-2]) * 5 + c[2:-1]) * 5 + c[3:]


_SCAN = {}


def _scan_init(fwd, rev, thresholds, strong, pad, near_from=0) -> None:
    _SCAN.update(fwd=fwd, rev=rev, thr=thresholds, strong=strong, pad=pad, near=near_from)


def _scan_chunk(task):
    """Sites per promoter of every motif, both strands (a site found on both strands at the same
    place, as palindromes are, counts once), for one chunk of promoters separated by Ns; also the
    'strong' sites, whose score passes the 10x stricter cut-off; and both again for the sites near the
    TSS only (starting at or after position `near` of the promoter)."""
    codes, n_genes, stride = task
    k4 = _kmer4(np.concatenate([codes, np.full(_SCAN["pad"], 4, dtype=np.uint8)]))
    n = len(codes)
    counts = np.zeros((n_genes, len(_SCAN["thr"])), dtype=np.uint16)
    strong, near, strong_near = np.zeros_like(counts), np.zeros_like(counts), np.zeros_like(counts)
    near_from = _SCAN.get("near", 0)
    for m, (thr, thr_s) in enumerate(zip(_SCAN["thr"], _SCAN["strong"])):
        sites = sites_s = None
        for tables in (_SCAN["fwd"][m], _SCAN["rev"][m]):
            acc = np.take(tables[0], k4[:n])
            for b in range(1, len(tables)):
                acc += np.take(tables[b], k4[4 * b:4 * b + n])
            found = np.flatnonzero(acc >= thr)
            found_s = found[acc[found] >= thr_s]
            sites = found if sites is None else np.union1d(sites, found)
            sites_s = found_s if sites_s is None else np.union1d(sites_s, found_s)
        counts[:, m] = np.minimum(np.bincount(sites // stride, minlength=n_genes), 65535)
        strong[:, m] = np.minimum(np.bincount(sites_s // stride, minlength=n_genes), 65535)
        close, close_s = sites[sites % stride >= near_from], sites_s[sites_s % stride >= near_from]
        near[:, m] = np.minimum(np.bincount(close // stride, minlength=n_genes), 65535)
        strong_near[:, m] = np.minimum(np.bincount(close_s // stride, minlength=n_genes), 65535)
    return counts, strong, near, strong_near


def promoter_codes(genome: dict, genes: pd.DataFrame, up: int, down: int) -> np.ndarray:
    """Base codes (A,C,G,T = 0..3, anything else 4) of each gene's promoter, from `up` bp before the
    TSS to `down` bp after it, read in the gene's direction; past a chromosome end is N."""
    length = up + down
    out = np.full((len(genes), length), 4, dtype=np.uint8)
    codes = {}
    for i, (chrom, s0, e, strand) in enumerate(zip(genes["Fasta_chrom"], genes["Start0"], genes["End"],
                                                   genes["Strand"])):
        if chrom not in codes:
            codes[chrom] = _BASE_CODE[np.frombuffer(genome[chrom].encode("ascii", "replace"), dtype=np.uint8)]
        c = codes[chrom]
        minus = strand == "-"
        tss = e - 1 if minus else s0
        a = tss - down + 1 if minus else tss - up
        lo, hi = max(0, a), min(len(c), a + length)
        row = np.full(length, 4, dtype=np.uint8)
        if hi > lo:
            row[lo - a:hi - a] = c[lo:hi]
        if minus:
            row = np.where(row < 4, 3 - row, row)[::-1]
        out[i] = row
    return out


def _sha1_file(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _workers(threads: int) -> int:
    return max(1, threads if threads and threads > 0 else (os.cpu_count() or 1))


JASPAR_SOURCE, RICE_TF_SOURCE = "JASPAR", "rice TF"


def load_motif_sets(args, known_genes=None) -> list:
    """[(ID, name, counts, source, TF genes)]: JASPAR motifs, plus rice TF motifs (PlantTFDB) whose IDs
    or matrix IDs say which rice TF gene binds them. Identical rice matrices (one Arabidopsis motif
    transferred to several paralogues) are scanned once and keep all their TF genes."""
    motifs = []
    if args.jaspar and Path(args.jaspar).exists():
        motifs += [(i, n, m, JASPAR_SOURCE, "") for i, n, m in read_motifs(args.jaspar)]
    if args.tf_motifs and Path(args.tf_motifs).exists():
        by_matrix, _ = read_tf_motif_info(args.tf_motif_info)
        rap_to_msu = defaultdict(set)
        if Path(args.rap_msu).exists():
            for rap, msu in load_rap_msu(args.rap_msu).itertuples(index=False):
                rap_to_msu[rap].add(msu)
        merged = {}
        for mid, name, mat in read_motifs(args.tf_motifs):
            genes = set()
            for token in (mid, name):
                g = gene_level_id(token)
                if MSU_LOCUS_RE.fullmatch(g):
                    genes.add(g)
                elif RAP_GENE_RE.fullmatch(g):
                    genes |= rap_to_msu.get(g, set())
                genes.update(gene_level_id(x) for x in by_matrix.get(token, ()))
            if known_genes is not None:
                genes &= known_genes
            key = (name, mat.round(4).tobytes())
            if key in merged:
                merged[key][4].update(genes)
            else:
                merged[key] = [mid, name, mat, RICE_TF_SOURCE, set(genes)]
        motifs += [(i, n, m, s, ";".join(sorted(g))) for i, n, m, s, g in merged.values()]
    return motifs


def run_motifs(args) -> None:
    have = [p for p in (args.jaspar, args.tf_motifs) if p and Path(p).exists()]
    if not have:
        raise MissingDependency(f"no motif file ({args.jaspar}); run the download step (JASPAR plant motifs), "
                                "or give rice TF motifs with --tf-motifs")
    require_files("motifs", [("gene BED file (run the bed step)", args.bed), ("genome FASTA", args.genome)])
    genes = read_bed(args.bed).drop_duplicates("Gene_ID").reset_index(drop=True)
    ids = genes["Gene_ID"].tolist()
    motifs = load_motif_sets(args, set(ids))
    feat, out = Path(args.features_dir), Path(args.out_dir)
    cache = feat / "motif_hits.npz"
    settings = {"motif_files_sha1": [_sha1_file(p) for p in have] + ([_sha1_file(args.tf_motif_info)]
                                     if args.tf_motif_info and Path(args.tf_motif_info).exists() else []),
                "gene_ids_sha1": hashlib.sha1("\n".join(ids).encode()).hexdigest(),
                "promoter": f"-{args.motif_up}..+{args.motif_down} bp around the TSS",
                "near_tss": f"-{min(args.motif_near, args.motif_up)}..+{args.motif_down} bp counted apart",
                "pvalue": args.motif_pvalue, "genome": Path(args.genome).name}
    sources = Counter(m[3] for m in motifs)
    with_tf = sum(bool(m[4]) for m in motifs if m[3] == RICE_TF_SOURCE)
    if sources.get(RICE_TF_SOURCE) and not with_tf:
        log("motifs", "WARNING none of the rice TF motifs could be tied to an MSU gene (check --tf-motif-info)")
    if cache.exists() and not args.force:
        try:
            with np.load(cache, allow_pickle=False) as z:
                old = json.loads(str(z["settings"]))
        except Exception:  # unreadable or from another version: count again
            old = None
        if old == settings:
            log("motifs", f"motif sites already counted for these genes, motifs and settings ({cache}); "
                          "--force counts again")
            return
    log("motifs", ", ".join(f"{n} {s} motifs" for s, n in sources.items())
                  + (f" ({with_tf} of them tied to the rice TF genes that bind them)" if with_tf else "")
                  + f"; reading genome {args.genome}")
    genome = read_fasta(args.genome)
    genes["Fasta_chrom"] = match_chromosomes(genes["Chrom"], list(genome))
    placed = genes["Fasta_chrom"].notna().to_numpy()
    if not placed.any():
        raise PipelineError(f"no BED chromosome names match the genome FASTA "
                            f"(BED: {sorted(set(genes['Chrom']))[:5]}; FASTA: {list(genome)[:5]})")
    proms = np.full((len(genes), args.motif_up + args.motif_down), 4, dtype=np.uint8)
    proms[placed] = promoter_codes(genome, genes[placed], args.motif_up, args.motif_down)
    del genome
    base = np.bincount(proms.ravel(), minlength=5)[:4].astype(float)
    at, gc = (base[0] + base[3]) / 2, (base[1] + base[2]) / 2
    bg = np.array([at, gc, gc, at]) / (2 * (at + gc))      # the promoters' own composition, both strands

    fwd, rev, thr, strong, p_at, widths = [], [], [], [], [], []
    for _, _, cnt, _, _ in motifs:
        S = motif_scores(cnt, bg)
        t, p = score_threshold(S, bg, args.motif_pvalue)
        fwd.append(_block_tables(S))
        rev.append(_block_tables(S[::-1, ::-1]))           # reverse complement: other strand
        thr.append(t)
        strong.append(max(t, score_threshold(S, bg, args.motif_pvalue / 10)[0]))
        p_at.append(p)
        widths.append(len(S))
    sep = max(widths) + 4                                    # Ns between promoters: no site spans two
    stride = proms.shape[1] + sep
    pad = 4 * max(len(t) for t in fwd) + 4
    tasks = []
    for s in range(0, len(proms), 2000):
        block = proms[s:s + 2000]
        tasks.append((np.hstack([block, np.full((len(block), sep), 4, dtype=np.uint8)]).ravel(), len(block), stride))
    workers = min(_workers(args.threads), len(tasks))
    near_bp = min(args.motif_near, args.motif_up)
    near_from = args.motif_up - near_bp                     # promoter position where the near part starts
    log("motifs", f"scanning {int(placed.sum()):,} promoters (-{args.motif_up}..+{args.motif_down} bp) x "
                  f"{len(motifs)} motifs, both strands, p <= {args.motif_pvalue:g}, on {workers} CPU core(s)"
                  + (f"; sites within {near_bp} bp of the TSS are also counted apart" if near_from > 0 else ""))
    results, started = [None] * len(tasks), time.time()
    prog = Progress("motifs", len(proms), "promoters", every=30)

    def progress(done_n):
        prog.update(done=min(done_n * 2000, len(proms)))

    if workers > 1 and "fork" in multiprocessing.get_all_start_methods():
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with warnings.catch_warnings():  # Python warns about fork in threaded programs; the workers only count
            warnings.simplefilter("ignore", DeprecationWarning)
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"),
                                     initializer=_scan_init, initargs=(fwd, rev, thr, strong, pad, near_from)) as ex:
                futures = {ex.submit(_scan_chunk, t): i for i, t in enumerate(tasks)}
                for done_n, fut in enumerate(as_completed(futures), 1):
                    results[futures[fut]] = fut.result()
                    progress(done_n)
    else:
        _scan_init(fwd, rev, thr, strong, pad, near_from)
        for i, t in enumerate(tasks):
            results[i] = _scan_chunk(t)
            progress(i + 1)
    counts = np.vstack([r[0] for r in results])
    counts_strong = np.vstack([r[1] for r in results])
    counts_near = np.vstack([r[2] for r in results])
    counts_strong_near = np.vstack([r[3] for r in results])
    for c_ in (counts, counts_strong, counts_near, counts_strong_near):
        c_[~placed] = 0

    feat.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.stem + ".tmp.npz")
    _, family = read_tf_motif_info(args.tf_motif_info) if args.tf_motifs else ({}, {})
    np.savez_compressed(tmp, gene_ids=np.array([str(g) for g in ids], dtype=str), placed=placed, counts=counts,
                        counts_strong=counts_strong, counts_near=counts_near, counts_strong_near=counts_strong_near,
                        promoter_bp=np.array([args.motif_up, near_bp, args.motif_down]),
                        strong_pvalue=np.array(args.motif_pvalue / 10),
                        motif_ids=np.array([str(m[0]) for m in motifs], dtype=str),
                        motif_names=np.array([str(m[1]) for m in motifs], dtype=str),
                        motif_source=np.array([m[3] for m in motifs], dtype=str),
                        motif_tf_genes=np.array([m[4] for m in motifs], dtype=str),
                        tf_family_genes=np.array(sorted(family), dtype=str),
                        tf_family_names=np.array([family[g] for g in sorted(family)], dtype=str),
                        threshold_bits=np.array(thr) / SCORE_SCALE, pvalue_at_threshold=np.array(p_at),
                        settings=np.array(json.dumps(settings), dtype=str))
    os.replace(tmp, cache)
    has = counts[placed] > 0
    reachable = np.array(p_at) <= args.motif_pvalue
    table = pd.DataFrame({"Motif_ID": [m[0] for m in motifs], "TF_name": [m[1] for m in motifs],
                          "Source": [m[3] for m in motifs], "Rice_TF_genes": [m[4] for m in motifs], "Width": widths,
                          "Score_cutoff_bits": np.round(np.array(thr) / SCORE_SCALE, 2),
                          "P_value_at_cutoff": [float(f"{p:.3g}") for p in p_at],
                          "Can_reach_p": np.where(reachable, "yes", "no (too short or vague: no sites)"),
                          "Promoters_with_site": has.sum(axis=0), "Share_of_promoters": np.round(has.mean(axis=0), 4),
                          "Promoters_with_strong_site": (counts_strong[placed] > 0).sum(axis=0),
                          "Mean_sites_per_promoter": np.round(counts[placed].mean(axis=0), 3),
                          f"Mean_sites_within_{near_bp}bp": np.round(counts_near[placed].mean(axis=0), 3)})
    save_csv(table, out / "motif_summary.csv")
    common = int((table["Share_of_promoters"] > 0.5).sum())
    log("motifs", f"done in {(time.time() - started) / 60:.1f} min: median {np.median(counts[placed].sum(axis=1)):.0f} "
                  f"sites per promoter -> {cache}; per-motif summary -> {out / 'motif_summary.csv'}"
                  + (f" ({common} motifs occur in most promoters and carry little information)" if common else ""))
    if (~reachable).any():
        log("motifs", f"  {int((~reachable).sum())} motif(s) are so short or vague that even a perfect match is "
                      f"commoner than p = {args.motif_pvalue:g}; they get no sites (--motif-pvalue 1e-3 includes them)")
    update_summary(args.out_dir, "motifs", {**settings, "motifs": len(motifs), "promoters": int(placed.sum()),
                                            "genes_not_on_genome": int((~placed).sum()),
                                            "background_gc": round(float(2 * gc / (2 * (at + gc))), 4)})


# --------------------------------------------------------------------------------------------
# step 8: proteins and protein embeddings (ESM-2)
# --------------------------------------------------------------------------------------------

_GENETIC_CODE = dict(zip((a + b + c for a in "TCAG" for b in "TCAG" for c in "TCAG"),
                         "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"))
ESM_DEFAULT = "facebook/esm2_t33_650M_UR50D"


def translate(cds: str) -> str:
    """Standard genetic code; a final stop is dropped, internal stops and unclear codons become X."""
    protein = "".join(_GENETIC_CODE.get(cds[i:i + 3], "X") for i in range(0, len(cds) - 2, 3))
    return protein[:-1].replace("*", "X") if protein.endswith("*") else protein.replace("*", "X")


def parse_cds(gff_path) -> dict:
    """gene -> (transcript, [(chrom, start0, end, strand, phase)]) for one transcript per gene: the
    .1 model when there is one (MSU's usual representative), otherwise the longest coding one."""
    cds, parent_of, genes = defaultdict(list), {}, set()
    with open_text(gff_path) as fh:
        for line in fh:
            if line.startswith("##FASTA"):
                break
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 9:
                continue
            if p[2] == "gene":
                gid = _gff_attr(p[8], "ID")
                if gid:
                    genes.add(gid)
            elif p[2] == "CDS":
                parent = _gff_attr(p[8], "Parent")
                if parent:
                    phase = int(p[7]) if p[7] in ("0", "1", "2") else 0
                    for par in parent.split(","):
                        cds[par].append((p[0], int(p[3]) - 1, int(p[4]), p[6], phase))
            else:
                fid, parent = _gff_attr(p[8], "ID"), _gff_attr(p[8], "Parent")
                if fid and parent:
                    parent_of.setdefault(fid, parent.split(",")[0])

    def gene_of(feature_id):
        for _ in range(4):
            if feature_id in genes:
                return feature_id
            feature_id = parent_of.get(feature_id)
            if feature_id is None:
                return None
        return None

    by_gene = defaultdict(list)
    for tx, segs in cds.items():
        g = gene_of(tx)
        if g is not None:
            by_gene[g].append((tx, segs))
    return {g: min(txs, key=lambda t: (not t[0].endswith(".1"), -sum(e - s for _, s, e, _, _ in t[1]), t[0]))
            for g, txs in by_gene.items()}


def cds_protein(genome: dict, chrom: str, segs) -> str:
    segs = sorted(segs, key=lambda x: x[1])
    seq = "".join(genome[chrom][s:e] for _, s, e, _, _ in segs)
    if segs[0][3] == "-":
        seq, phase = revcomp(seq), segs[-1][4]    # translation starts at the right-most CDS
    else:
        phase = segs[0][4]
    return translate(seq[phase:])


def read_proteins(path) -> dict:
    """gene -> protein sequence; with several isoforms per gene, the .1 model, else the longest."""
    best = {}
    for name, seq in read_fasta(path).items():
        gene = gene_level_id(name)
        seq = re.sub(r"[^A-Z]", "", seq.rstrip("*").replace("*", "X"))
        if len(seq) < 10:
            continue
        rank = (name.endswith(".1"), len(seq))
        if gene not in best or rank > best[gene][0]:
            best[gene] = (rank, seq)
    return {g: s for g, (_, s) in best.items()}


def run_proteins(args) -> None:
    if Path(args.proteins).exists():
        log("proteins", f"using existing {args.proteins} (delete it to make it again)")
        return
    require_files("proteins", [("MSU GFF3", args.gff), ("genome FASTA", args.genome)])
    models = parse_cds(args.gff)
    if not models:
        raise MissingDependency(f"{args.gff} has no CDS lines, so proteins cannot be made from it; give a "
                                "protein FASTA instead with --proteins (e.g. MSU all.pep)")
    log("proteins", f"translating {len(models):,} genes from {args.gff}; reading genome {args.genome}")
    genome = read_fasta(args.genome)
    names = {c: f for c, f in zip(sorted({s[0][0] for _, s in models.values()}),
                                  match_chromosomes(sorted({s[0][0] for _, s in models.values()}), list(genome)))}
    Path(args.proteins).parent.mkdir(parents=True, exist_ok=True)
    part = Path(f"{args.proteins}.part")
    written, short, lost = 0, 0, 0
    with open(part, "w", encoding="utf-8", newline="\n") as out:
        for gene in sorted(models):
            tx, segs = models[gene]
            chrom = names.get(segs[0][0])
            if chrom is None:
                lost += 1
                continue
            protein = cds_protein(genome, chrom, segs)
            if len(protein) < 10:
                short += 1
                continue
            out.write(f">{gene} model={tx}\n")
            for i in range(0, len(protein), 60):
                out.write(protein[i:i + 60] + "\n")
            written += 1
    os.replace(part, args.proteins)
    log("proteins", f"{written:,} proteins -> {args.proteins}"
                    + (f" ({short} shorter than 10 amino acids left out)" if short else "")
                    + (f" ({lost} on chromosomes missing from the genome)" if lost else ""))
    update_summary(args.out_dir, "proteins", {"proteins": written, "too_short": short, "chromosome_missing": lost})


# --------------------------------------------------------------------------------------------
# blast: protein sequence matches (gene names, RAP-DB and STRING links, relatives)
# --------------------------------------------------------------------------------------------
#
# Each MSU protein is searched with DIAMOND (fast) or NCBI BLAST+ blastp against the RAP-DB
# proteins, the STRING rice proteins and the other MSU proteins. A near-identical match (>= 98%
# identity over >= 90% of both proteins; for RAP-DB also on the same chromosome) is the same gene
# in the other annotation: it gives the RAP-DB name and places STRING proteins the ID tables miss.
# Other matches (>= 30% identity over half of both proteins) are relatives, shown with their names
# and what is known about them.

SAME_GENE_IDENTITY, SAME_GENE_COVER = 98.0, 0.9
RELATIVE_IDENTITY, RELATIVE_COVER = 30.0, 0.5
_HIT_FIELDS = ["qseqid", "sseqid", "pident", "length", "qlen", "slen", "qstart", "qend", "sstart", "send",
               "evalue", "bitscore"]
_VAGUE_NAME = re.compile(r"^\s*(?:expressed protein|hypothetical protein|conserved hypothetical protein.*|"
                         r"uncharacteri[sz]ed protein.*|protein of unknown function.*|unknown protein|"
                         r"non-protein coding transcript.*|(?:retro)?transposon.*|os\d{2}g\d{7} protein|"
                         r"loc_os\d{2}g\d{5}.*)?\s*$", re.I)


def _protein_tool(args):
    """('diamond' | 'blastp', program): --blast-path when given, else the first one found."""
    if args.blast_path:
        exe = args.blast_path
        if not (Path(exe).exists() or shutil.which(exe)):
            raise MissingDependency(f"--blast-path {exe} not found")
        name = Path(exe).name.lower()
        kind = "diamond" if "diamond" in name else "blastp" if "blastp" in name else ""
        if not kind:
            raise PipelineError(f"--blast-path {exe}: give the diamond or the blastp program")
        return kind, exe
    for name in (["diamond", "blastp"] if args.blast_tool == "auto" else [args.blast_tool]):
        exe = shutil.which(name)
        if exe:
            return name, exe
    raise MissingDependency("no protein search program found (DIAMOND or NCBI BLAST+). Install one into the "
                            "rice environment:  conda install -n rice -c bioconda -c conda-forge diamond   "
                            "(or: sudo apt install ncbi-blast+)")


def _run_tool(cmd, step="blast") -> None:
    """Runs a program, logging every 2 minutes that it is still running (it reports no progress)."""
    import tempfile
    started = time.time()
    name = f"{Path(str(cmd[0])).name} {cmd[1] if len(cmd) > 1 else ''}".strip()
    with tempfile.TemporaryFile() as err_fh, tempfile.TemporaryFile() as out_fh:
        try:
            proc = subprocess.Popen([str(c) for c in cmd], stdout=out_fh, stderr=err_fh)
        except OSError as exc:
            raise PipelineError(f"could not run {cmd[0]}: {exc}") from exc
        last = started
        while proc.poll() is None:
            time.sleep(1)
            if time.time() - last >= 120:
                last = time.time()
                log(step, f"  {name} still running ({_duration(last - started)})")
            MONITOR.update(int(time.time() - started), 0, f"s of {name}", None, None, "running")
        err_fh.seek(0)
        out_fh.seek(0)
        res = subprocess.CompletedProcess(cmd, proc.returncode, out_fh.read().decode("utf-8", "replace"),
                                          err_fh.read().decode("utf-8", "replace"))
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "").strip().splitlines()[-6:]
        raise PipelineError(f"{Path(str(cmd[0])).name} {cmd[1] if len(cmd) > 1 else ''} failed (exit "
                            f"{res.returncode}):\n  " + "\n  ".join(tail))
    log(step, f"  {Path(str(cmd[0])).name} {cmd[1] if len(cmd) > 1 else ''} done in {time.time() - started:.0f} s")


def _read_fasta_records(path) -> list:
    """[(first word of the header, rest of the header, sequence)]"""
    recs, head, chunks = [], None, []
    with open_text(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if head is not None:
                    recs.append((head[0], head[1], "".join(chunks)))
                parts = line[1:].strip().split(None, 1)
                head, chunks = ((parts[0] if parts else ""), (parts[1] if len(parts) > 1 else "")), []
            elif head is not None:
                chunks.append(line.strip())
    if head is not None:
        recs.append((head[0], head[1], "".join(chunks)))
    return recs


def _clean_id(tid) -> str:
    """'sp|Q0JQ12|X_ORYSJ' -> 'Q0JQ12'; 'LOC_Os01g01010.1|13101.m00001|protein' -> 'LOC_Os01g01010.1'."""
    parts = tid.split("|")
    if len(parts) >= 2 and parts[0] in ("sp", "tr"):
        return parts[1]
    return parts[0]


def _header_names(header) -> tuple:
    """(gene symbol, description) from the rest of a FASTA header: Ensembl/Plant GARDEN style
    ('gene_symbol:X description:Y'), UniProt style ('Name OS=... GN=X'), or plain text."""
    h = re.sub(r"\s+", " ", str(header)).strip()
    sym = re.search(r"\bgene_symbol:(.+?)(?=\s\w+:|$)", h)
    desc = re.search(r"\bdescription:(.+?)(?:\s\[Source:[^\]]*\])?(?:\s\(Os\d{2}t\d{7}-\d+\))?$", h)
    if sym or desc:
        return (sym.group(1).strip() if sym else ""), (desc.group(1).strip() if desc else "")
    m = re.match(r"(.+?)\sOS=", h)
    if m:
        gn = re.search(r"\bGN=(\S+)", h)
        return (gn.group(1) if gn else ""), m.group(1).strip()
    h = re.sub(r"^protein\s+", "", h)
    h = re.sub(r"\s*\((?:Os\d{2}t\d{7}-\d+)\)\s*$", "", h)
    if re.fullmatch(r"(?:\w+[:=]\S+\s?)*", h):   # only key=value fields: no name in it
        return "", ""
    return "", h


def _chromosome_of(gene) -> str:
    m = re.search(r"Os(\d{2}|Un|Sy)", str(gene))
    return m.group(1) if m else ""


def run_blast(args) -> None:
    if not Path(args.proteins).exists():
        raise MissingDependency(f"no protein FASTA yet ({args.proteins}); run the proteins step")
    kind, exe = _protein_tool(args)
    out, work = Path(args.out_dir), Path(args.features_dir) / "blast"
    work.mkdir(parents=True, exist_ok=True)
    query = read_proteins(args.proteins)
    sets = [("MSU", None)]
    if args.rap_proteins and Path(args.rap_proteins).exists():
        sets.append(("RAP", args.rap_proteins))
    else:
        log("blast", "no RAP-DB protein file (IRGSP-1.0_protein_<date>.fasta.gz, rapdb.dna.naro.go.jp > Download); "
                     "RAP-DB names by sequence are left out")
    seqs_p = args.string_sequences
    if seqs_p and Path(seqs_p).exists():
        sets.append(("STRING", seqs_p))
    else:
        other = _find_file(["*.protein.sequences.v*.fa*", "data/*.protein.sequences.v*.fa*"])
        log("blast", f"no STRING protein sequences for rice japonica ({seqs_p})"
                     + (f"; {other} is another organism (STRING {Path(other).name.split('.')[0]}: 39946 is indica) "
                        "and is not used" if other else "") + "; the download step fetches the japonica file")

    # one target file: the MSU proteins themselves (for relatives), RAP-DB and STRING
    target_info = {}         # target id -> (set, gene key, symbol, description)
    qpath, tpath = work / "query.faa", work / "targets.faa"
    with open(qpath, "w", encoding="utf-8", newline="\n") as fq, open(tpath, "w", encoding="utf-8", newline="\n") as ft:
        for gene in sorted(query):
            fq.write(f">{gene}\n{query[gene]}\n")
            ft.write(f">MSU__{gene}\n{query[gene]}\n")
            target_info[f"MSU__{gene}"] = ("MSU", gene, "", "")
        counts = {"MSU": len(query)}
        for name, path in sets[1:]:
            n = 0
            for tid, header, seq in _read_fasta_records(path):
                tid = _clean_id(tid)
                seq = re.sub(r"[^A-Z]", "", seq.upper().replace("*", ""))
                if len(seq) < 10 or not tid:
                    continue
                if name == "RAP":
                    m = RAP_TX_RE.search(tid) or RAP_TX_RE.search(header)
                    g = f"{m.group(1)}g{m.group(2)}" if m else (RAP_GENE_RE.findall(tid + " " + header) or [""])[0]
                    if not g:
                        continue
                else:
                    g = tid
                sym, desc = _header_names(header)
                key = f"{name}__{tid}"
                if key in target_info:
                    continue
                target_info[key] = (name, g, sym, desc)
                ft.write(f">{key}\n{seq}\n")
                n += 1
            counts[name] = n
    log("blast", f"{kind}: {len(query):,} MSU proteins against " + ", ".join(f"{n:,} {s}" for s, n in counts.items())
                 + " proteins")
    settings = {"tool": kind, "query": _sha1_file(qpath), "targets": _sha1_file(tpath),
                "max_targets": args.blast_max_targets, "evalue": 1e-5}
    hits_p, meta_p = work / "hits.tsv", work / "search.json"
    old = json.loads(meta_p.read_text()) if meta_p.exists() else None
    if hits_p.exists() and old == settings:
        log("blast", f"same proteins and settings as the last search: using {hits_p}")
    else:
        threads = _workers(args.threads)
        part = hits_p.with_suffix(".part")
        db = work / "targets"
        if kind == "diamond":
            _run_tool([exe, "makedb", "--in", tpath, "-d", db, "--threads", threads, "--quiet"])
            _run_tool([exe, "blastp", "-q", qpath, "-d", db, "-o", part, "--outfmt", "6", *_HIT_FIELDS,
                       "--max-target-seqs", args.blast_max_targets, "--evalue", "1e-5", "--sensitive",
                       "--threads", threads, "--quiet"])
        else:
            mk = shutil.which("makeblastdb") or str(Path(exe).with_name("makeblastdb"))
            _run_tool([mk, "-in", tpath, "-dbtype", "prot", "-out", db])
            log("blast", "  NCBI blastp is slow for a whole proteome (an hour or more); DIAMOND does the same in "
                         "minutes (conda install -n rice -c bioconda diamond)")
            _run_tool([exe, "-query", qpath, "-db", db, "-out", part, "-outfmt", "6 " + " ".join(_HIT_FIELDS),
                       "-max_target_seqs", args.blast_max_targets, "-evalue", "1e-5", "-num_threads", threads])
        os.replace(part, hits_p)
        meta_p.write_text(json.dumps(settings), encoding="utf-8")

    hits = pd.read_csv(hits_p, sep="\t", header=None, names=_HIT_FIELDS, dtype={"qseqid": str, "sseqid": str})
    hits = hits[hits["sseqid"].isin(target_info) & hits["qseqid"].isin(query)].copy()
    hits = hits.sort_values("bitscore", ascending=False).drop_duplicates(["qseqid", "sseqid"])
    hits["set"] = [target_info[s][0] for s in hits["sseqid"]]
    hits["gene"] = [target_info[s][1] for s in hits["sseqid"]]
    hits["qcov"] = ((hits["qend"] - hits["qstart"]).abs() + 1) / hits["qlen"]
    hits["scov"] = ((hits["send"] - hits["sstart"]).abs() + 1) / hits["slen"]
    near = (hits["pident"] >= SAME_GENE_IDENTITY) & (hits["qcov"] >= SAME_GENE_COVER) & (hits["scov"] >= SAME_GENE_COVER)

    # names of RAP-DB genes: the FASTA header, funRiceGenes (by RAP ID) and UniProt (by RAP ID)
    rap_sym, rap_desc = defaultdict(list), {}
    for key, (s, g, sym, desc) in target_info.items():
        if s == "RAP":
            if sym:
                rap_sym[g].append(sym)
            if desc and g not in rap_desc:
                rap_desc[g] = desc
    ra = rap_annotation_table(args)
    if ra is not None:
        for r, desc, syms in zip(ra["RAP_ID"], ra["Description"], ra["Symbols"]):
            if desc:
                rap_desc.setdefault(r, desc)
            rap_sym[r].extend(x for x in syms.split("; ") if x)
    if Path(args.fun_genes).exists():
        fg = pd.read_csv(args.fun_genes, sep="\t", dtype=str, keep_default_na=False, encoding="latin-1")
        for sym, rap_ids in zip(fg.get("Symbol", []), fg.get("RAPdb", [])):
            for r in RAP_GENE_RE.findall(str(rap_ids)):
                rap_sym[r].extend(x.strip() for x in str(sym).split("|") if x.strip())
    if Path(args.uniprot_tsv).exists():
        up = pd.read_csv(args.uniprot_tsv, sep="\t", dtype=str, keep_default_na=False)
        loc_c = next((c for c in up.columns if "ordered locus" in c.lower()), None)
        if loc_c and "Protein names" in up.columns:
            for loc, pname, gnames in zip(up[loc_c], up["Protein names"], up.get("Gene Names", [""] * len(up))):
                for r in RAP_GENE_RE.findall(loc):
                    rap_desc.setdefault(r, pname.split(" (")[0].strip())
                    rap_sym[r].extend(x for x in str(gnames).split() if not _LOCUS_LIKE.match(x))

    labels = _read_out(out / "function_labels.csv")
    known = dict(zip(labels["MSU_ID"], labels["Categories"])) if labels is not None else {}
    funrice = _read_out(out / "funricegenes_by_gene.csv")
    msu_sym = {g: s.split(";")[0].strip() for g, s in zip(funrice["MSU_ID"], funrice["Gene_symbols"]) if s} \
        if funrice is not None else {}
    loci = load_locus_info(args.locus_info) if Path(args.locus_info).exists() else pd.DataFrame(
        columns=["MSU_ID", "Annotation"])
    annotation = dict(zip(loci["MSU_ID"], loci["Annotation"]))
    table_raps = defaultdict(set)
    if Path(args.rap_msu).exists():
        for r, m in load_rap_msu(args.rap_msu).itertuples(index=False):
            table_raps[m].add(r)

    # same gene in RAP-DB
    rap = hits[(hits["set"] == "RAP") & near]
    rap = rap[[_chromosome_of(q) == _chromosome_of(g) for q, g in zip(rap["qseqid"], rap["gene"])]]
    rap = rap.assign(listed=[g in table_raps.get(q, ()) for q, g in zip(rap["qseqid"], rap["gene"])])
    rap = rap.sort_values(["listed", "bitscore"], ascending=False).drop_duplicates("qseqid").set_index("qseqid")

    # STRING: near-identical and each other's best match
    st = hits[(hits["set"] == "STRING") & near]
    best_q = st.drop_duplicates("gene")[["gene", "qseqid"]]
    best_t = st.drop_duplicates("qseqid")[["qseqid", "gene", "pident"]]
    string_pairs = best_t.merge(best_q, on=["gene", "qseqid"])
    string_pairs.rename(columns={"gene": "STRING_ID", "qseqid": "MSU_ID", "pident": "Identity"}).to_csv(
        work / "string_by_sequence.tsv", sep="\t", index=False)
    string_of = dict(zip(string_pairs["qseqid"], zip(string_pairs["gene"], string_pairs["pident"])))

    # relatives among the MSU proteins
    rel = hits[(hits["set"] == "MSU") & (hits["gene"] != hits["qseqid"]) & (hits["pident"] >= RELATIVE_IDENTITY)
               & (hits["qcov"] >= RELATIVE_COVER) & (hits["scov"] >= RELATIVE_COVER)]
    rel = rel.groupby("qseqid", sort=False).head(10)
    pd.DataFrame({"gene_a": rel["qseqid"], "gene_b": rel["gene"], "identity": rel["pident"].round(1),
                  "cover": np.minimum(rel["qcov"], rel["scov"]).round(3), "bitscore": rel["bitscore"]}).to_csv(
        work / "protein_relatives.tsv.gz", sep="\t", index=False, compression="gzip")

    def name_of(g):
        rap_g = rap.at[g, "gene"] if g in rap.index else ""
        sym = msu_sym.get(g) or next(iter(dict.fromkeys(rap_sym.get(rap_g, []))), "")
        ann, rd = annotation.get(g, ""), rap_desc.get(rap_g, "")
        desc = ann if ann and not _VAGUE_NAME.match(ann) else (rd if rd and not _VAGUE_NAME.match(rd) else ann)
        return sym, desc

    rel_of = {q: grp for q, grp in rel.groupby("qseqid", sort=False)}

    rows = []
    for g in sorted(query):
        rap_g = rap_tx = rap_id = table = ""
        if g in rap.index:
            hit = rap.loc[g]
            rap_g, rap_tx, rap_id = hit["gene"], hit["sseqid"].split("__", 1)[1], f"{hit['pident']:.1f}"
            listed = table_raps.get(g, set())
            table = "agrees" if rap_g in listed else (f"table says {', '.join(sorted(listed))}" if listed
                                                       else "not in the table")
        mine = rel_of.get(g, rel.iloc[0:0])
        studied, others = [], []
        for h, pid in zip(mine["gene"], mine["pident"]):
            sym, desc = name_of(h)
            if h in known:
                studied.append(f"{sym or h} ({h}) {pid:.0f}% [{known[h] or 'studied'}]")
            label = sym or (desc[:50] if desc else "")
            others.append(f"{label + ' ' if label else ''}({h}) {pid:.0f}%")
        sg = string_of.get(g)
        rows.append({"MSU_ID": g, "RAP_ID_by_sequence": rap_g, "RAP_transcript": rap_tx, "RAP_identity": rap_id,
                     "RAP_MSU_table": table,
                     "RAP_symbols": "; ".join(dict.fromkeys(rap_sym.get(rap_g, []))) if rap_g else "",
                     "RAP_description": rap_desc.get(rap_g, "") if rap_g else "",
                     "STRING_protein": sg[0] if sg else "", "STRING_identity": f"{sg[1]:.1f}" if sg else "",
                     "Closest_studied_relatives": "; ".join(studied[:3]), "Closest_relatives": "; ".join(others[:3])})
    table = pd.DataFrame(rows)
    save_csv(table, out / "protein_matches.csv")
    n_same = int((table["RAP_ID_by_sequence"] != "").sum())
    agree = int((table["RAP_MSU_table"] == "agrees").sum())
    added = int((table["RAP_MSU_table"] == "not in the table").sum())
    differ = int(table["RAP_MSU_table"].str.startswith("table says").sum())
    with_rel = int((table["Closest_relatives"] != "").sum())
    with_studied = int((table["Closest_studied_relatives"] != "").sum())
    if "RAP" in counts:
        log("blast", f"RAP-DB: {n_same:,} of {len(table):,} MSU proteins have the same gene in RAP-DB "
                     f"(>= {SAME_GENE_IDENTITY:g}% identical over >= {SAME_GENE_COVER:.0%} of both): {agree:,} agree "
                     f"with the RAP-MSU table, {added:,} add a RAP ID the table lacks, {differ:,} differ from it")
    if "STRING" in counts:
        log("blast", f"STRING: {len(string_pairs):,} STRING proteins matched to MSU loci by sequence (the ppi step "
                     "uses them for proteins its ID tables cannot place)")
    log("blast", f"relatives (>= {RELATIVE_IDENTITY:g}% identity over half of both proteins): {with_rel:,} genes have "
                 f"one, {with_studied:,} a studied one -> {out / 'protein_matches.csv'}")
    update_summary(args.out_dir, "blast", {"tool": kind, "proteins": len(table), "targets": counts,
                                           "rap_same_gene": n_same, "rap_table_agrees": agree, "rap_added": added,
                                           "rap_differs": differ, "string_by_sequence": len(string_pairs),
                                           "genes_with_relatives": with_rel, "genes_with_studied_relatives": with_studied})


class ESMEncoder:
    """ESM-2 protein language model through Hugging Face transformers; one vector per protein: the
    last layer averaged over the protein's residues (the start and end tokens left out)."""

    @staticmethod
    def unavailable(model):
        for name, what in (("torch", "PyTorch (pip install torch)"),
                           ("transformers", "Hugging Face transformers (pip install transformers)")):
            try:
                found = importlib.util.find_spec(name) is not None
            except (ImportError, ValueError):
                found = False
            if not found:
                return f"the protein-embed step needs {what}"
        p = Path(str(model))
        if p.exists():
            if not (p / "config.json").exists():
                return f"{model} is not a model folder (no config.json)"
        elif not re.fullmatch(r"[\w.-]+/[\w.-]+", str(model)):
            return f"no protein model at {model} (give a folder or a Hugging Face name such as {ESM_DEFAULT})"
        return None

    def __init__(self, model, device, dtype):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise MissingDependency(f"the protein-embed step needs PyTorch and transformers ({exc})") from exc
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if dtype == "auto":
            dtype = "bf16" if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
        self.dtype_name = dtype
        torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        try:   # ESM's pooling layer is not trained and not needed
            net = _from_pretrained(AutoModel, model, torch_dtype, add_pooling_layer=False)
        except TypeError:
            net = _from_pretrained(AutoModel, model, torch_dtype)
        self.model = net.to(self.device).eval()
        max_pos = int(getattr(self.model.config, "max_position_embeddings", 1026) or 1026)
        self.max_len = max(64, min(1022, max_pos - 4))   # longer proteins are embedded in pieces
        log("protein-embed", f"{model} loaded on {self.device} ({dtype})")

    def __call__(self, seqs) -> np.ndarray:
        torch = self.torch
        enc = self.tokenizer(list(seqs), return_tensors="pt", padding=True)
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        with torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=mask)
            hidden = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]).float()
            vectors = [hidden[b, 1:1 + len(s)].mean(dim=0) for b, s in enumerate(seqs)]
        return torch.stack(vectors).cpu().numpy()


def run_protein_embed(args) -> None:
    from numpy.lib.format import open_memmap

    if not Path(args.proteins).exists():
        raise MissingDependency(f"no protein FASTA at {args.proteins}; run the proteins step first")
    prots = read_proteins(args.proteins)
    if not prots:
        raise PipelineError(f"{args.proteins}: no protein sequences")
    ids = sorted(prots)
    d = Path(args.features_dir) / "esm"
    meta_p, ids_p, emb_p, done_p = d / "meta.json", d / "gene_ids.txt", d / "embeddings.npy", d / "done.npy"
    if args.force:
        for p in (meta_p, ids_p, emb_p, done_p):
            p.unlink(missing_ok=True)
    settings = {"model": Path(str(args.esm_model)).name, "n_genes": len(ids),
                "gene_ids_sha1": hashlib.sha1("\n".join(ids).encode()).hexdigest(),
                "proteins_sha1": hashlib.sha1("".join(prots[g] for g in ids).encode()).hexdigest()}
    d.mkdir(parents=True, exist_ok=True)
    meta, done = None, None
    if meta_p.exists():
        old = json.loads(meta_p.read_text(encoding="utf-8"))
        old_done = np.load(done_p) if done_p.exists() else None
        if all(old.get(k) == v for k, v in settings.items()):
            meta = old
            usable = old_done is not None and len(old_done) == len(ids) and emb_p.exists()
            done = old_done if usable else np.zeros(len(ids), dtype=bool)
        elif old_done is not None and old_done.any():
            raise PipelineError(f"the protein embedding cache in {d} was made with another model or protein "
                                "file; use --force to replace it")
    if meta is None:
        for p in (emb_p, done_p):
            p.unlink(missing_ok=True)
        meta = dict(settings, dim=None)
        ids_p.write_text("\n".join(ids) + "\n", encoding="utf-8")
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        done = np.zeros(len(ids), dtype=bool)
    todo = np.flatnonzero(~done)
    if len(todo) == 0:
        log("protein-embed", f"all {len(ids):,} proteins already embedded in {d}")
        return
    reason = ESMEncoder.unavailable(args.esm_model)
    if reason:
        raise MissingDependency(reason)
    log("protein-embed", f"{len(ids) - len(todo):,} of {len(ids):,} proteins already cached; embedding "
                         f"{len(todo):,} with {args.esm_model}")
    encoder = ESMEncoder(args.esm_model, args.device, args.dtype)
    budget = max(encoder.max_len, args.esm_batch_tokens)

    def encode(pieces):
        """Pieces in groups whose padded size stays within the token budget (shortest first)."""
        order = sorted(range(len(pieces)), key=lambda i: len(pieces[i]))
        vectors, group = [None] * len(pieces), []
        for i in order + [None]:
            if i is not None and (len(group) + 1) * len(pieces[i]) <= budget:
                group.append(i)
                continue
            if group:
                for j, v in zip(group, encoder([pieces[j] for j in group])):
                    vectors[j] = v
            group = [i] if i is not None else []
        return vectors

    emb = open_memmap(emb_p, mode="r+") if meta.get("dim") and emb_p.exists() else None
    order = sorted(todo, key=lambda i: len(prots[ids[i]]))
    started = last_save = time.time()
    finished = 0
    lengths = np.array([len(prots[g]) for g in ids], dtype=np.float64)   # long proteins take longer: the
    residues = float(lengths[done].sum())                                 # time left follows amino acids
    prog = Progress("protein-embed", len(ids), "proteins", done=int(done.sum()), work=lengths.sum(),
                    work_done=residues)
    try:
        for b in range(0, len(order), 64):
            batch = order[b:b + 64]
            pieces, owner = [], []
            for i in batch:
                s = prots[ids[i]]
                for k in range(0, len(s), encoder.max_len):
                    pieces.append(s[k:k + encoder.max_len])
                    owner.append(i)
            vectors = encode(pieces)
            if emb is None:
                meta["dim"] = int(len(vectors[0]))
                meta["dtype"] = getattr(encoder, "dtype_name", "unknown")
                meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                emb = open_memmap(emb_p, mode="w+", dtype=np.float32, shape=(len(ids), meta["dim"]))
            sums = defaultdict(lambda: [0.0, 0])
            for i, piece, v in zip(owner, pieces, vectors):   # long proteins: length-weighted mean of pieces
                sums[i][0] = sums[i][0] + np.asarray(v, dtype=np.float64) * len(piece)
                sums[i][1] += len(piece)
            for i, (total, n_res) in sums.items():
                emb[i] = (total / n_res).astype(np.float32)
                done[i] = True
            finished += len(batch)
            residues += float(lengths[batch].sum())
            now = time.time()
            if now - last_save > 120 or finished == len(todo):
                emb.flush()
                _save_done(done_p, done)
                last_save = now
            prog.update(done=int(done.sum()), work_done=residues)
    finally:
        if emb is not None:
            emb.flush()
            _save_done(done_p, done)
    update_summary(args.out_dir, "protein-embed", {**settings, "dim": meta["dim"], "embedded": int(done.sum())})
    log("protein-embed", f"done: {int(done.sum()):,} proteins -> {d}")


def load_vector_cache(d):
    """(gene IDs, vectors) from an embedding cache folder (OGR or ESM-2), or None if there is none."""
    d = Path(d)
    paths = [d / "gene_ids.txt", d / "embeddings.npy", d / "done.npy"]
    if not all(p.exists() for p in paths):
        return None
    ids = [line for line in paths[0].read_text(encoding="utf-8").split("\n") if line]
    done = np.load(paths[2])
    if len(ids) != len(done) or not done.any():
        return None
    keep = np.flatnonzero(done)
    emb = np.load(paths[1], mmap_mode="r")
    return [ids[i] for i in keep], np.asarray(emb[keep], dtype=np.float32)


# --------------------------------------------------------------------------------------------
# step 9: ppi (STRING protein links)
# --------------------------------------------------------------------------------------------
#
# STRING scores each pair of proteins per kind of evidence. Two kinds are left out because they
# would let the model read the answer instead of predicting it: text-mining (co-mention in the
# same abstracts that funRiceGenes keywords come from) and curated databases (pathways and
# complexes assigned from known functions). The rest are recombined the way STRING does.

STRING_CHANNELS_USED = ["neighborhood", "fusion", "cooccurence", "coexpression", "experimental"]
STRING_PRIOR = 0.041


def string_score(channels) -> np.ndarray:
    """STRING's combined score of the given channels (0..1 each): the prior is removed from each
    channel, the channels are combined as independent evidence, and the prior is added back."""
    s = np.clip((np.asarray(channels, dtype=float) - STRING_PRIOR) / (1 - STRING_PRIOR), 0, 1)
    total = 1 - np.prod(1 - s, axis=1)
    return total + STRING_PRIOR * (1 - total)


STRING_DETAILED_HINT = (f"download {STRING_TAXON}.{STRING_LINKS}.txt.gz from {string_url(STRING_URL, STRING_LINKS)} "
                        f"(or {STRING_PAGE}: 'protein network data (full network, incl. subscores per channel)') into "
                        "data/")


def run_ppi(args) -> None:
    if not Path(args.string_links).exists():
        plain = _find_file([f"{STRING_TAXON}.protein.links.v*.txt*", f"data/{STRING_TAXON}.protein.links.v*.txt*"])
        raise MissingDependency(
            f"no STRING links file with a score per evidence channel at {args.string_links}"
            + (f" ({plain} has only STRING's total score, which includes text-mining of the same papers the "
               "labels come from, so it cannot be used)" if plain else "")
            + f"; run the download step, or {STRING_DETAILED_HINT}")
    require_files("ppi", [("gene BED file (run the bed step)", args.bed)])
    out, feat = Path(args.out_dir), Path(args.features_dir)
    known = set(read_bed(args.bed)["Gene_ID"])
    rap_to_msu = defaultdict(set)
    if Path(args.rap_msu).exists():
        for rap, msu in load_rap_msu(args.rap_msu).itertuples(index=False):
            rap_to_msu[rap].add(msu)
    acc_to_msu = defaultdict(set)
    up = _read_out(out / "uniprot_by_gene.csv")
    if up is not None:
        for acc, msu in zip(up["UniProt_accession"], up["MSU_ID"]):
            acc_to_msu[acc].add(msu)
    mapping = defaultdict(set)

    def place(sid, text):
        for msu in MSU_LOCUS_RE.findall(text):
            if msu in known:
                mapping[sid].add(msu)
        raps = RAP_GENE_RE.findall(text) + [f"{a}g{b}" for a, b in RAP_TX_RE.findall(text)]
        for rap in raps:
            mapping[sid].update(m for m in rap_to_msu.get(rap, ()) if m in known)
        mapping[sid].update(m for m in acc_to_msu.get(text, ()) if m in known)

    if Path(args.string_aliases).exists():
        with open_text(args.string_aliases) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 2:
                    place(parts[0], parts[1].strip())
    else:
        log("ppi", f"no STRING aliases file ({args.string_aliases}); placing STRING proteins through UniProt only")
    tried = set(mapping)
    by_seq = Path(args.features_dir) / "blast" / "string_by_sequence.tsv"   # blast step: same protein sequence
    seq_placed = 0
    if by_seq.exists():
        seq_map = pd.read_csv(by_seq, sep="\t", dtype=str, keep_default_na=False)
        for sid, msu in zip(seq_map["STRING_ID"], seq_map["MSU_ID"]):
            if sid not in tried:
                tried.add(sid)
                place(sid, sid.split(".", 1)[-1])
            if not mapping.get(sid) and msu in known:
                mapping[sid].add(msu)
                seq_placed += 1
        if seq_placed:
            log("ppi", f"{seq_placed:,} STRING proteins placed by protein sequence (blast step) that the ID tables "
                       "could not place")
    edges, rows, text_only, proteins = {}, 0, 0, set()
    prog = Progress("ppi", 0, "STRING link rows read", every=30)
    with open_text(args.string_links) as fh:
        for chunk in pd.read_csv(fh, sep=" ", chunksize=1_000_000, dtype=str):
            missing = [c for c in STRING_CHANNELS_USED + ["combined_score"] if c not in chunk.columns]
            if missing:
                raise PipelineError(
                    f"{args.string_links} has only the columns {list(chunk.columns)}: that is STRING's plain links "
                    "file, whose single score includes text-mining of the same papers the labels come from. "
                    f"The pipeline needs the 'detailed' file with a score per evidence channel: {STRING_DETAILED_HINT}")
            rows += len(chunk)
            prog.update(done=rows)
            for sid in pd.unique(pd.concat([chunk["protein1"], chunk["protein2"]])):
                proteins.add(sid)
                if sid not in tried:
                    tried.add(sid)
                    place(sid, sid.split(".", 1)[-1])     # 39947.A0A0P0WST9 -> UniProt accession
            score = string_score(chunk[STRING_CHANNELS_USED].astype(float).to_numpy() / 1000.0)
            keep = score >= args.ppi_min_score
            text_only += int(((chunk["combined_score"].astype(float) >= 400) & ~keep).sum())
            for (p1, p2), s in zip(chunk.loc[keep, ["protein1", "protein2"]].to_numpy(), score[keep]):
                a_set, b_set = mapping.get(p1), mapping.get(p2)
                if not a_set or not b_set or len(a_set) > 3 or len(b_set) > 3:
                    continue   # not placed, or one STRING protein for many loci (too vague)
                for a in a_set:
                    for b in b_set:
                        if a != b:
                            key = (a, b) if a < b else (b, a)
                            if s > edges.get(key, 0.0):
                                edges[key] = float(s)
    placed = {sid for sid in proteins if 0 < len(mapping.get(sid, ())) <= 3}
    in_string = sorted({m for sid in placed for m in mapping[sid]})
    feat.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([(a, b, round(s, 4)) for (a, b), s in sorted(edges.items())],
                         columns=["gene_a", "gene_b", "score"])
    table.to_csv(feat / "ppi_edges.tsv.gz", sep="\t", index=False, compression="gzip")
    (feat / "ppi_genes.txt").write_text("\n".join(in_string) + "\n", encoding="utf-8")
    linked = len(set(table["gene_a"]) | set(table["gene_b"]))
    log("ppi", f"STRING: {len(proteins):,} proteins, {len(placed):,} placed on MSU loci; {rows:,} link rows -> "
               f"{len(table):,} gene pairs with score >= {args.ppi_min_score} without text-mining/database "
               f"evidence, covering {linked:,} genes -> {feat / 'ppi_edges.tsv.gz'}")
    log("ppi", f"  {text_only:,} link rows that STRING rates medium or better rest only on text-mining or "
               "curated databases and were left out")
    update_summary(args.out_dir, "ppi", {"string_proteins": len(proteins), "placed_on_msu": len(placed),
                                         "msu_loci_in_string": len(in_string), "gene_pairs": len(table),
                                         "genes_with_links": linked, "min_score": args.ppi_min_score,
                                         "channels_used": STRING_CHANNELS_USED,
                                         "rows_only_textmining_or_database": text_only})


# --------------------------------------------------------------------------------------------
# step 10: coexp (co-expression neighbours)
# --------------------------------------------------------------------------------------------

DEFAULT_ATLAS = "data/atlas.tsv"
_CONTROL_WORD = re.compile(r"^(normal|control|controls|ck|mock|untreated|non ?treated|no treatment|none|water|blank|"
                           r"wt|wild ?type|natural|standard|optimal|ambient|nontreatment|non treatment)$")
_DOSE = re.compile(r"[\s_\-]*\(?(\d+(?:\.\d+)?)\s*(?:um|µm|μm|mm|nm|pm|m|mg/l|g/l|ug/ml|mg/ml|%|c|°c|degc|h|hr|hrs|"
                   r"hours?|d|days?|min|mins?|minutes?|w|wk|weeks?|dap|daf|dag|x)?\)?(?=$|[\s_\-&+,;/)])", re.I)


def treatment_key(text):
    """'ABA_20uM' -> ('aba', False); 'Mock_4h', 'Normal', 'ABA_0uM&GA_0uM' -> ('control', True);
    '' -> (None, False). Doses and times are dropped; a dose of 0 means not applied."""
    t = str(text).strip().lower()
    if t in ("", "nan", "na", "n/a", "-", "unknown", "not available", "not applicable"):
        return None, False
    kept = []
    for part in re.split(r"[&+;,/]|\band\b", t):
        part = part.strip()
        if not part:
            continue
        doses = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", part)]
        name = re.sub(r"[^a-z.]+", " ", _DOSE.sub(" ", part)).strip(" .")
        if not name or (doses and all(d == 0 for d in doses)) or _CONTROL_WORD.match(name):
            continue
        kept.append(name)
    return (" & ".join(sorted(set(kept))), False) if kept else ("control", True)


# ---- the experiment sheet: sample groups, what each one is, and what it is compared with --------
#
# Samples are grouped by their experiment name without the replicate number ("Root_1h-Pi_r2" ->
# "Root_1h-Pi") inside a batch: same tissue, development stage, read length and layout, which in
# an SRA-derived sheet is almost always one study. A treated group is compared only with control
# groups of its own batch (same genotype, same time point when there is one), never with another
# study's samples. How each group was read is written to data/conditions.tsv, where it can be
# checked and corrected; rows you change are kept as you left them.

CONDITION_KINDS = ["control", "treatment", "genotype", "genotype+treatment", "unclear"]
_REP_SUFFIX = re.compile(r"[\s_\-.]*(?:r|rep|replicate|bio|br)\.?\s*\d+\s*$", re.I)
_TIME_TOKEN = re.compile(r"(\d+(?:\.\d+)?)\s?(h|hr|hrs|hour|hours|d|day|days|min|mins|w|wk|wks|week|weeks)(?![a-z])")
_TIME_UNIT = {"h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h", "d": "d", "day": "d", "days": "d",
              "min": "min", "mins": "min", "w": "w", "wk": "w", "wks": "w", "week": "w", "weeks": "w"}
_NUTRIENTS = {"pi": "phosphate", "phosphate": "phosphate", "phosphorus": "phosphate", "nitrogen": "nitrogen",
              "nitrate": "nitrogen", "ammonium": "nitrogen", "no3": "nitrogen", "potassium": "potassium",
              "fe": "iron", "iron": "iron", "zn": "zinc", "zinc": "zinc", "sulfur": "sulfur", "sulphur": "sulfur",
              "sulfate": "sulfur", "mg": "magnesium", "magnesium": "magnesium", "cu": "copper", "copper": "copper",
              "mn": "manganese", "manganese": "manganese", "si": "silicon", "silicon": "silicon", "boron": "boron",
              "calcium": "calcium"}
_MACRONUTRIENTS = {"phosphate", "nitrogen", "potassium", "sulfur", "magnesium", "calcium"}
_RESUPPLY_WORDS = {"re", "resupply", "resupplied", "recovery", "recover", "replete", "readdition"}
_DROUGHT = re.compile(r"(?<![a-z0-9])(?:dr|drought|dehydration|dehydrated|water[\s_\-]*(?:deficit|stress|withheld|"
                      r"withholding))(?![a-z0-9])")
_WELL_WATERED = re.compile(r"(?<![a-z0-9])(?:ww|well[\s_\-]*watered|irrigated)(?![a-z0-9])")
_WILD_TYPE = re.compile(r"(?<![a-z])(?:wt|wild[\s_\-]*type|wildtype)(?![a-z])")
_INDUCER = re.compile(r"(?<![a-z])(?:dex|dexamethasone|estradiol|beta-estradiol|doxycycline|tetracycline)(?![a-z])")
_LINE_MARK = re.compile(r"mutant|rnai|knock[\s_\-]*(?:out|down)|(?<![a-z])(?:ko|ox|oe|kd|amir)(?![a-z])|overexpress|"
                        r"35s|transgenic|crispr|t-dna|cas9|(?<![a-z])line(?![a-z])|-gr(?![a-z])")
_KNOWN_TREATMENT = re.compile(
    r"drought|dehydrat|osmotic|(?<![a-z])peg|mannitol|sorbitol|salt|nacl|salin|sodium|alkal|cold|chill|freez|"
    r"low[\s_\-]*temp|heat|high[\s_\-]*temp|submerg|flood|hypox|anoxi|anaerob|(?<![a-z])dark|(?<![a-z])light|"
    r"(?<![a-z])uv|shade|ozone|wound|(?<![a-z])aba(?![a-z])|abscisic|(?<![a-z])gas?(?![a-z])|gibberell|"
    r"(?<![a-z])(?:iaa|naa|2,4-d)(?![a-z])|auxin|cytokinin|(?<![a-z])(?:ba|bap|tdz)(?![a-z])|kinetin|zeatin|"
    r"brassino|(?<![a-z])(?:bl|br|ebl)(?![a-z])|ethylene|ethephon|(?<![a-z])acc(?![a-z])|jasmon|(?<![a-z])"
    r"(?:ja|meja)(?![a-z])|salicyl|(?<![a-z])sa(?![a-z])|strigol|gr24|cadmium|(?<![a-z])(?:cd|as|al|cu|zn|fe|mn|hg|"
    r"pb|ni|cr)(?![a-z])|arsen|alumin|copper|zinc|iron|manganese|mercury|lead|nickel|chrom|nitrogen|nitrate|"
    r"ammonium|phosph|potassium|sulfur|sulphur|magnesium|calcium|boron|silic|infect|inocul|pathogen|fung|bacteri|"
    r"virus|viral|xanthomonas|(?<![a-z])(?:xoo|xoc|rsv|rbsdv|rdv)(?![a-z])|magnaporthe|oryzae|blast|rhizoctonia|"
    r"blight|planthopper|(?<![a-z])bph(?![a-z])|insect|herbivor|chitin|flg22|elicitor|h2o2|peroxide|viologen|"
    r"paraquat|ozone|sucrose|glucose|sugar|(?<![a-z])co2(?![a-z])|elevated")
_ALIASES = {"aba": "abscisic acid", "ga": "gibberellin", "gas": "gibberellin", "cd": "cadmium", "as": "arsenic", "al": "aluminium", "hg": "mercury", "pb": "lead", "nacl": "salt",
            "peg": "osmotic stress (PEG)", "meja": "jasmonate", "ja": "jasmonate", "sa": "salicylic acid",
            "iaa": "auxin", "naa": "auxin", "acc": "ethylene (ACC)", "bl": "brassinosteroid", "ebl": "brassinosteroid",
            "ba": "cytokinin", "bap": "cytokinin", "h2o2": "hydrogen peroxide"}


def _group_name(name) -> str:
    """'Root_1h-Pi_r2' -> 'Root_1h-Pi': the experiment name without its replicate number."""
    s = re.sub(r"\s+", " ", str(name)).strip()
    return _REP_SUFFIX.sub("", s).strip(" _-.") or s


def _times(group) -> frozenset:
    return frozenset(f"{float(n):g}{_TIME_UNIT[u]}" for n, u in _TIME_TOKEN.findall(str(group)))


def _name_tokens(group) -> set:
    words = set(re.findall(r"[a-z0-9]+", str(group).lower()))
    return words - {"dr", "ww", "pi", "re", "wt"} - {w for w in words if _TIME_TOKEN.fullmatch(w)}


def _nutrient_state(text, group):
    """(nutrient, 'starvation' | 'resupply' | 'sufficient') from 'Pi-_0uM', 'WT_Pi+', '-Pi', 'Fe deficiency',
    'Pi-_0uM&Pi+_0.323 mM' ... ; a group named like 'Root_21d+1hRe' with a sufficient dose = resupply."""
    for sym, nutrient in _NUTRIENTS.items():
        s = re.escape(sym)
        zero = (rf"|(?<![a-z0-9]){s}[\s_\-]*0+(?:\.0+)?\s*(?:um|µm|μm|mm|nm|m|mg/l|g/l)?(?![0-9.])"
                if nutrient in _MACRONUTRIENTS else "")   # a zero micronutrient dose may be a toxicity control
        minus = re.search(rf"(?<![a-z0-9]){s}\s*[-−](?![a-z])|[-−]\s*{s}(?![a-z0-9])|"
                          rf"(?<![a-z0-9]){s}[\s_\-]*(?:starv|deficien|depriv|free|limit|omission)|"
                          rf"(?:low|no|without|minus)[\s_\-]*{s}(?![a-z0-9])" + zero, text)
        plus = re.search(rf"(?<![a-z0-9]){s}\s*\+|\+\s*{s}(?![a-z0-9])|(?<![a-z0-9]){s}[\s_\-]*(?:suffic|replete|"
                         rf"normal|full)", text)
        if minus and plus:
            return nutrient, "resupply"
        if minus:
            return nutrient, "starvation"
        if plus:
            tokens = {t.lower() for t in re.findall(r"[A-Z]?[a-z]+|\d+[a-z]*", str(group))}
            return nutrient, ("resupply" if tokens & _RESUPPLY_WORDS else "sufficient")
    return None


def rule_condition(treatment, group="") -> dict:
    """How the keyword rules read one sample group: kind, condition, genotype (the text before the
    condition, for matching e.g. 'Osbhlh148-DR' with 'Osbhlh148-WW') and whether it was recognised."""
    t = re.sub(r"\s+", " ", str(treatment or "")).strip().lower()
    text = t if t not in ("", "nan", "na", "n/a", "-", "unknown") else str(group).lower()
    res = {"kind": "unclear", "condition": "", "genotype": "", "reference": "control"}
    if not text:
        return res
    marks = [m.start() for rx in (_DROUGHT, _WELL_WATERED) for m in rx.finditer(text)]
    marks += [m.start() for sym in _NUTRIENTS for m in re.finditer(rf"(?<![a-z0-9])[-+]?\s*{re.escape(sym)}"
                                                                    rf"\s*[-+](?![a-z])|[-+]\s*{re.escape(sym)}"
                                                                    rf"(?![a-z0-9])", text)]
    prefix = text[:min(marks)].strip(" _-:+&") if marks else ""
    res["genotype"] = "wild type" if (not prefix or _WILD_TYPE.fullmatch(prefix)) else prefix
    nut = _nutrient_state(text, group)
    if nut:
        nutrient, state = nut
        if state == "sufficient":
            res.update(kind="control", condition="control")
        else:
            res.update(kind="treatment" if res["genotype"] == "wild type" else "genotype+treatment",
                       condition=f"{nutrient} {state}",
                       reference=f"{nutrient} starvation" if state == "resupply" else "control")
        return res
    if _DROUGHT.search(text):
        res.update(kind="treatment" if res["genotype"] == "wild type" else "genotype+treatment", condition="drought")
        return res
    if _WELL_WATERED.search(text):
        res.update(kind="control", condition="control")
        return res
    key, is_control = treatment_key(text)
    single = not re.search(r"[&;,/]|\+(?![a-z]*$)", text.replace("+dex", "").replace("+ dex", ""))
    if is_control:
        res.update(kind="control", condition="control")
    elif _WILD_TYPE.search(text) and single and (not _KNOWN_TREATMENT.search(re.sub(_WILD_TYPE, " ", text))
                                                 or _INDUCER.search(text)):
        res.update(kind="control", condition="control", genotype="wild type")   # e.g. WT-DEX, WT2007
    elif _LINE_MARK.search(text):
        gene = re.search(r"35s[:\-_ ]*([a-z0-9.\-]+?)(?:[_\-]*-?gr)?(?:[^a-z0-9.]|$)", text)
        induced = _INDUCER.search(text)
        name = (f"induced {gene.group(1)}" if gene and induced else
                re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.:]+", " ", text)).strip())
        res.update(kind="genotype+treatment" if induced else "genotype", condition=name,
                   genotype=gene.group(1) if gene else name)
    elif key and _KNOWN_TREATMENT.search(key):
        res.update(kind="treatment", condition=" + ".join(_ALIASES.get(k, k) for k in key.split(" & ")))
    else:
        res.update(kind="unclear", condition=key or "")
    return res


def sample_groups(meta, exp_ids) -> pd.DataFrame:
    """One row per sample group (batch + experiment name without replicate), with its samples."""
    cols = {str(c).strip().lower(): c for c in meta.columns}
    id_c = cols.get("experiment id")
    if id_c is None:
        return pd.DataFrame()
    name_c = cols.get("experiment name")
    tis_c = next((cols[k] for k in cols if k.startswith("tissue")), None)
    trt_c = next((cols[k] for k in cols if k.startswith("treatment")), None)
    stage_c = next((cols[k] for k in cols if "stage" in k), None)
    len_c = next((cols[k] for k in cols if "read length" in k or k.startswith("read len")), None)
    lay_c = next((cols[k] for k in cols if "layout" in k), None)
    rows = {_norm_key(r[id_c]): r for r in meta.to_dict("records")}

    def field(r, c):
        v = r.get(c, "") if c else ""
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else re.sub(r"\s+", " ", str(v)).strip()

    groups = {}
    for e in exp_ids:
        r = rows.get(e)
        if r is None:
            continue
        tissue = field(r, tis_c)
        rl = field(r, len_c)
        rl = rl[:-2] if re.fullmatch(r"\d+\.0", rl) else rl
        batch = " | ".join(x for x in (tissue or "tissue not given", field(r, stage_c), f"{rl} bp" if rl else "",
                                       field(r, lay_c)) if x)
        group = _group_name(field(r, name_c) or e)
        g = groups.setdefault((batch, group), {"Batch": batch, "Group": group, "Tissue": tissue, "samples": [],
                                               "treatments": []})
        g["samples"].append(e)
        g["treatments"].append(field(r, trt_c))
    out = []
    for g in groups.values():
        g["Treatment"] = Counter(g["treatments"]).most_common(1)[0][0]
        out.append(g)
    return pd.DataFrame(out, columns=["Batch", "Group", "Tissue", "samples", "treatments", "Treatment"])


_RESISTANT_END = re.compile(r"(?:^|[-_\s.])(?:r|res|resistant|incompatible)$", re.I)
_SUSCEPTIBLE_END = re.compile(r"(?:^|[-_\s.])(?:s|sus|susceptible|compatible)$", re.I)


def _pair_resistance(units: pd.DataFrame, readings: dict) -> None:
    """Groups named alike except for a final R / S (resistant / susceptible, e.g. 'Leaf_T2-PiZt-11-R' and
    'Leaf_T2-PiZt-11-S'): the resistant group is compared with its susceptible partner."""
    for batch, grp in units.groupby("Batch", sort=False):
        res, sus = {}, {}
        for g in grp["Group"]:
            m = _RESISTANT_END.search(g)
            if m:
                res[g[:m.start()].lower()] = g
                continue
            m = _SUSCEPTIBLE_END.search(g)
            if m:
                sus[g[:m.start()].lower()] = g
        for stem, g in res.items():
            if stem in sus:
                readings[(batch, g)] = {"kind": "genotype+treatment", "condition": "resistant vs susceptible reaction",
                                        "genotype": stem, "reference": "susceptible reaction"}
                readings[(batch, sus[stem])] = {"kind": "control", "condition": "susceptible reaction",
                                                "genotype": stem, "reference": "control"}


def _rule_references(units: pd.DataFrame, readings: dict) -> dict:
    """For each treated group, the control groups of its batch: same genotype (else wild type), same time
    point when there is one, and the most similar name; a resupply group is compared with the starved one."""
    refs = {}
    for batch, grp in units.groupby("Batch", sort=False):
        members = list(grp["Group"])
        for g in members:
            rd = readings[(batch, g)]
            if rd["kind"] in ("control", "unclear"):
                continue
            if rd["reference"] == "control":   # plain controls (a susceptible partner is a reference only for its R)
                cands = [c for c in members if readings[(batch, c)]["kind"] == "control"
                         and readings[(batch, c)]["condition"] == "control"]
            else:
                cands = [c for c in members if readings[(batch, c)]["condition"] == rd["reference"]
                         and readings[(batch, c)]["genotype"] == rd["genotype"]]
            if rd["kind"] == "genotype":
                cands = [c for c in cands if readings[(batch, c)]["genotype"] == "wild type"]
            else:
                same = [c for c in cands if readings[(batch, c)]["genotype"] == rd["genotype"]]
                cands = same or [c for c in cands if readings[(batch, c)]["genotype"] == "wild type"]
            t = _times(g)
            same_t = [c for c in cands if _times(c) == t]
            cands = same_t or cands
            if len(cands) > 1:
                tok = _name_tokens(g)
                score = {c: len(tok & _name_tokens(c)) for c in cands}
                best = max(score.values())
                cands = [c for c in cands if score[c] == best]
            refs[(batch, g)] = [c for c in cands if c != g]
    return refs


CONDITION_RULES = (
    "You read an RNA-seq experiment sheet for rice. The sample groups below are from ONE batch (same tissue, "
    "development stage, read length and layout, so most likely one study). Each group is named by its experiment "
    "name without the replicate number and has its Treatment text. For every group give:\n"
    "- kind: control (untreated, mock, normal, wild type, well-watered, normal nutrient supply, or the wild type "
    "given the same inducer as an inducible line), treatment (a stress, hormone, chemical, nutrient change or "
    "pathogen applied to wild type), genotype (a mutant, transgenic, RNAi or other line, without other treatment), "
    "genotype+treatment, or unclear\n"
    "- condition: a short general name of what was done, the same words for the same kind of thing, for example "
    "phosphate starvation, phosphate resupply, drought, cadmium, abscisic acid, gibberellin, abscisic acid + "
    "gibberellin, salt, cold, heat, bacterial infection, fungal infection, induced OSH1, mutant oscmt3a. For a "
    "control: control\n"
    "- genotype: wild type, or the line\n"
    "- compared_with: the groups of this batch that are its proper reference: the same genotype without the "
    "treatment, at the same time point when there are time points (wild type for a line; the still-starved group "
    "for a resupply); [] for a control or when no group fits\n"
    "- note: one short sentence for a biologist on what the group is; say when you are unsure\n"
    "Name conventions: -R / -S at the end mark a resistant / susceptible line or reaction (compare R with the S "
    "group named the same way); T with a number is a treatment or replicate number.\n"
    "Use only the sheet and general knowledge of plant experiments.\n"
    'Reply as JSON only: {"groups": [{"group": "...", "kind": "...", "condition": "...", "genotype": "...", '
    '"compared_with": ["..."], "note": "..."}]}\n')


def _llm_conditions(args, units: pd.DataFrame, batches) -> tuple:
    """The local language model's reading of each batch of the sheet: {(batch, group): reading}, model."""
    import requests
    session, base, model = _ollama_session(args)
    schema_ok = isinstance(_ollama_json_format(session, base, {"type": "object"}), dict)
    cache_p = Path(args.features_dir) / "llm_conditions.jsonl"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_p.exists():
        for line in cache_p.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                cache[rec["key"]] = rec["reply"]
            except (ValueError, KeyError):
                continue
    readings = {}
    prog = Progress("coexp", len(batches), "batches of the sheet read", every=30)
    with open(cache_p, "a", encoding="utf-8") as fh:
        for batch, grp in units.groupby("Batch", sort=True):
            if batch not in batches:
                continue
            prog.update()
            members = list(grp["Group"])
            listing = "\n".join(f"- {g} (Treatment: {t or 'not given'}; {len(s)} sample{'s' if len(s) > 1 else ''})"
                                for g, t, s in zip(grp["Group"], grp["Treatment"], grp["samples"]))
            prompt = CONDITION_RULES + f"\nBatch: {batch}\nGroups:\n{listing}\n"
            schema = {"type": "object", "required": ["groups"], "properties": {"groups": {"type": "array", "items": {
                "type": "object", "required": ["group", "kind", "condition", "genotype", "compared_with", "note"],
                "properties": {"group": {"type": "string", "enum": members},
                               "kind": {"type": "string", "enum": CONDITION_KINDS},
                               "condition": {"type": "string"}, "genotype": {"type": "string"},
                               "compared_with": {"type": "array", "items": {"type": "string", "enum": members}},
                               "note": {"type": "string"}}}}}}
            key = hashlib.sha1((model + "\n" + prompt).encode()).hexdigest()
            if key not in cache:
                reply = None
                for attempt in range(2):
                    try:
                        resp = session.post(f"{base}/api/generate", timeout=(10, 900), json={
                            "model": model, "prompt": prompt, "stream": False,
                            "format": schema if schema_ok else "json",
                            "options": {"temperature": 0, "num_ctx": 8192,
                                        "num_predict": min(6000, 160 * len(members) + 200)}})
                        resp.raise_for_status()
                        text = re.sub(r"<think>.*?</think>", "", str(resp.json().get("response", "")), flags=re.S)
                        reply = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip()))
                        if isinstance(reply, dict):
                            break
                        reply = None
                    except ValueError:
                        reply = None
                    except requests.RequestException as exc:
                        log("coexp", f"WARNING Ollama stopped answering ({type(exc).__name__}); the remaining "
                                     "groups are read by the rules")
                        _ollama_unload(session, base, model)
                        return readings, model
                cache[key] = reply
                fh.write(json.dumps({"key": key, "batch": batch, "reply": reply}) + "\n")
                fh.flush()
            reply = cache[key]
            items = reply.get("groups", []) if isinstance(reply, dict) else []
            for it in items if isinstance(items, list) else []:
                if not isinstance(it, dict) or str(it.get("group", "")) not in members:
                    continue
                g = str(it["group"])
                kind = str(it.get("kind", "")).strip().lower()
                if kind not in CONDITION_KINDS:
                    continue
                refs = it.get("compared_with", [])
                refs = [str(r) for r in (refs if isinstance(refs, list) else [refs]) if str(r) in members and str(r) != g]
                cond = re.sub(r"\s+", " ", str(it.get("condition", ""))).strip().lower()
                readings[(batch, g)] = {"kind": kind, "condition": "control" if kind == "control" else cond,
                                        "genotype": re.sub(r"\s+", " ", str(it.get("genotype", ""))).strip(),
                                        "compared_with": [] if kind == "control" else refs,
                                        "note": re.sub(r"\s+", " ", str(it.get("note", ""))).strip()}
    _ollama_unload(session, base, model)
    return readings, model


CONDITION_COLUMNS = ["Batch", "Group", "Treatment", "Samples", "Experiment_IDs", "Kind", "Condition", "Genotype",
                     "Compared_with", "Use", "Note", "Rules_reading", "Source", "Check"]
_CONDITION_HEADER = ("# How each group of samples in the experiment sheet was read, and what it is compared with "
                     "(coexp step). Correct Kind, Condition, Compared_with (groups of the same batch, separated by "
                     "' | ') or Use (yes/no) as needed: rows you change are kept as they are. Delete a row, or the "
                     "file, to have it read again.\n")


def _condition_check(row) -> str:
    return hashlib.sha1("\t".join(str(row.get(c, "")) for c in ("Kind", "Condition", "Genotype", "Compared_with",
                                                                 "Use")).encode()).hexdigest()[:10]


def read_conditions(path):
    if not Path(path).exists():
        return None
    with open_text(path) as fh:
        text = "".join(line for line in fh if not line.startswith("#"))
    if not text.strip():
        return None
    table = pd.read_csv(io.StringIO(text), sep="\t", dtype=str, keep_default_na=False)
    missing = [c for c in ("Batch", "Group", "Kind", "Condition", "Compared_with", "Use") if c not in table.columns]
    if missing:
        raise PipelineError(f"{path}: columns missing ({', '.join(missing)}); delete the file to have it written again")
    return table


def interpret_conditions(args, meta, exp_ids, rules_only=False) -> pd.DataFrame:
    """Reads every sample group of the sheet and writes data/conditions.tsv. The rules come first: the
    local language model (--llm-model) is used only for groups the rules cannot use (not recognised, or
    treated with no control found in their batch). Where the model reads a group the rules can use in
    another way, the rules' reading stays and the model's is written in the Note column for you to
    check. Rows changed by hand are kept as they are. Returns one row per group with its samples."""
    units = sample_groups(meta, exp_ids)
    if units.empty:
        return units
    rule = {(b, g): rule_condition(t, g) for b, g, t in zip(units["Batch"], units["Group"], units["Treatment"])}
    _pair_resistance(units, rule)
    rule_refs = _rule_references(units, rule)
    old = None if rules_only else read_conditions(args.conditions)
    kept = {}
    if old is not None:
        for row in old.to_dict("records"):
            k = (row["Batch"], row["Group"])
            edited = row.get("Check", "") != _condition_check(row)
            if edited or row.get("Source", "") == "edited":   # model rows are read again (from its cache)
                kept[k] = dict(row, Source="edited")
    todo = [k for k in zip(units["Batch"], units["Group"]) if k not in kept]
    llm, model = {}, ""
    if todo and not rules_only and getattr(args, "llm_model", ""):
        try:
            llm, model = _llm_conditions(args, units, {b for b, _ in todo})
        except MissingDependency as exc:
            log("coexp", f"WARNING the experiment sheet is read by the rules only: {exc}")
    rows, disagree, filled = [], 0, 0
    for u in units.to_dict("records"):
        k = (u["Batch"], u["Group"])
        rd = rule[k]
        rules_reading = f"{rd['kind']}: {rd['condition']}" if rd["condition"] else rd["kind"]
        rules_usable = rd["kind"] == "control" or (rd["kind"] != "unclear" and bool(rule_refs.get(k))
                                                   and bool(rd["condition"]))
        base = {"Batch": u["Batch"], "Group": u["Group"], "Treatment": u["Treatment"],
                "Samples": str(len(u["samples"])), "Experiment_IDs": ", ".join(u["samples"][:8])
                + (" ..." if len(u["samples"]) > 8 else ""), "Rules_reading": rules_reading}
        m = llm.get(k)
        differs = m is not None and m["kind"] != rd["kind"] and "unclear" not in (m["kind"], rd["kind"])
        disagree += differs
        if k in kept:
            row = {**{c: kept[k].get(c, "") for c in CONDITION_COLUMNS}, **base}
        elif m is not None and not rules_usable and m["kind"] != "unclear":
            filled += 1
            row = dict(base, Kind=m["kind"], Condition=m["condition"], Genotype=m["genotype"],
                       Compared_with=" | ".join(m["compared_with"]), Source=model,
                       Note="; ".join(x for x in (m["note"], f"the rules read it as {rules_reading}"
                                                  + ("" if rd["kind"] == "unclear" else " with no control found")) if x))
        else:
            refs = rule_refs.get(k, [])
            note = ("not recognised: give --llm-model, or fill in Kind, Condition and Compared_with and set Use to yes"
                    if rd["kind"] == "unclear" else
                    "no control group found in this batch" if rd["kind"] != "control" and not refs else "")
            if differs:
                note = "; ".join(x for x in (note, (
                    f"the language model read it as {m['kind']}: {m['condition'] or '-'}"
                    + (f" vs {' | '.join(m['compared_with'])}" if m["compared_with"] else "")
                    + "; the rules' reading is used (change Kind, Condition and Compared_with if the model is right)"))
                    if x)
            row = dict(base, Kind=rd["kind"], Condition=rd["condition"], Genotype=rd["genotype"],
                       Compared_with=" | ".join(refs), Note=note, Source="rules")
        if k not in kept:
            usable = row["Kind"] in ("treatment", "genotype", "genotype+treatment") and row["Compared_with"] \
                and row["Condition"]
            row["Use"] = "yes" if usable else ("-" if row["Kind"] == "control" else "no")
            row["Check"] = _condition_check(row)
        rows.append(row)
    table = pd.DataFrame(rows, columns=CONDITION_COLUMNS).sort_values(["Batch", "Group"], kind="stable")
    if not rules_only:
        Path(args.conditions).parent.mkdir(parents=True, exist_ok=True)
        with open(args.conditions, "w", encoding="utf-8", newline="") as fh:
            fh.write(_CONDITION_HEADER)
            table.to_csv(fh, sep="\t", index=False)
        n_use = int((table["Use"] == "yes").sum())
        log("coexp", f"experiment sheet: {len(table):,} sample groups in {table['Batch'].nunique():,} batches; "
                     f"{n_use:,} treated groups compared with controls of their own batch -> {args.conditions} "
                     f"(read by the rules" + (f", {filled:,} group{'s' if filled != 1 else ''} the rules could not use "
                                              f"read by {model}" if llm else "")
                     + (f"; {len(kept):,} rows kept as you changed them" if kept else "") + ")")
        if disagree:
            log("coexp", f"  {disagree:,} group{'s' if disagree != 1 else ''} read differently by the model and the "
                         "rules: where the rules could use the group their reading is kept and the model's is in the "
                         "Note column (check those rows)")
        unclear = table[table["Use"] == "no"]
        if len(unclear):
            log("coexp", f"  {len(unclear):,} group{'s' if len(unclear) != 1 else ''} not used (unclear, or no control "
                         "in their batch): "
                         + ", ".join(unclear["Group"].head(8)) + (" ..." if len(unclear) > 8 else ""))
    by_key = {(b, g): s for b, g, s in zip(units["Batch"], units["Group"], units["samples"])}
    tissue_of = dict(zip(zip(units["Batch"], units["Group"]), units["Tissue"]))
    table["samples"] = [by_key[(b, g)] for b, g in zip(table["Batch"], table["Group"])]
    table["Tissue"] = [tissue_of[(b, g)] for b, g in zip(table["Batch"], table["Group"])]
    return table.reset_index(drop=True)


def duplicate_columns(X) -> list:
    """(duplicate column, first identical column) pairs: the same run listed twice in a sheet."""
    seen, dups = {}, []
    for j in range(X.shape[1]):
        key = hashlib.sha1(np.round(np.asarray(X[:, j], dtype=np.float64), 4).tobytes()).hexdigest()
        if key in seen:
            dups.append((j, seen[key]))
        else:
            seen[key] = j
    return dups


def condition_groups(X, exp_ids, meta, units=None):
    """Expression per tissue (mean of its samples) and per condition (mean change of the treated samples
    against the control groups they are matched with, in their own batch). X: genes x samples, log scale.
    units: the table from interpret_conditions (read by the rules when not given)."""
    cols = {str(c).strip().lower(): c for c in meta.columns}
    if cols.get("experiment id") is None or not any(k.startswith(("tissue", "treatment")) for k in cols):
        return None
    if units is None:
        units = interpret_conditions(None, meta, exp_ids, rules_only=True)
    col_of = {e: j for j, e in enumerate(exp_ids)}
    tis_c = next((cols[k] for k in cols if k.startswith("tissue")), None)
    rows = {_norm_key(r[cols["experiment id"]]): r for r in meta.to_dict("records")}
    tissue = []
    for e in exp_ids:
        v = rows.get(e, {}).get(tis_c, "") if tis_c else ""
        tissue.append("" if v is None or (isinstance(v, float) and np.isnan(v)) else re.sub(r"\s+", " ", str(v)).strip())
    report, t_names, t_cols, shown = [], [], [], {}
    for t in tissue:
        if t:
            shown.setdefault(t.lower(), t)
    for low, label in sorted(shown.items()):
        idx = [j for j, t in enumerate(tissue) if t.lower() == low]
        if len(idx) >= 2:
            t_names.append(label)
            t_cols.append(X[:, idx].mean(axis=1))
            report.append(("tissue", label, len(idx), "", ", ".join(exp_ids[j] for j in idx[:6]), ""))
    responses, used, pooled = defaultdict(list), defaultdict(list), defaultdict(list)
    no_control = 0
    if units is not None and len(units):
        samples_of = {(b, g): s for b, g, s in zip(units["Batch"], units["Group"], units["samples"])}
        for u in units.to_dict("records"):
            if u["Use"] != "yes" or u["Kind"] not in ("treatment", "genotype", "genotype+treatment"):
                continue
            refs = [r.strip() for r in str(u["Compared_with"]).split("|") if r.strip()]
            ctrl = [col_of[e] for r in refs for e in samples_of.get((u["Batch"], r), []) if e in col_of]
            treated = [col_of[e] for e in u["samples"] if e in col_of]
            if not ctrl:
                no_control += 1
                continue
            name = f"{u['Condition']} ({u['Tissue'] or 'tissue not given'})"
            base = X[:, ctrl].mean(axis=1)
            for j in treated:
                responses[name].append(X[:, j] - base)
                used[name].append((exp_ids[j], len(ctrl)))
            pooled[name].append(u["Group"])
    r_names, r_cols = [], []
    for key in sorted(responses):
        r_names.append(key)
        r_cols.append(np.mean(responses[key], axis=0))
        report.append(("treatment", key, len(used[key]), f"{sum(n for _, n in used[key]) / len(used[key]):.1f}",
                       ", ".join(e for e, _ in used[key][:6]), "; ".join(pooled[key][:6])
                       + (" ..." if len(pooled[key]) > 6 else "")))
    T = np.column_stack(t_cols).astype(np.float32) if t_cols else np.zeros((len(X), 0), dtype=np.float32)
    R = np.column_stack(r_cols).astype(np.float32) if r_cols else np.zeros((len(X), 0), dtype=np.float32)
    table = pd.DataFrame(report, columns=["Type", "Name", "Samples", "Mean_untreated_samples_compared",
                                          "Example_experiments", "Sample_groups"])
    return t_names, T, r_names, R, table, no_control


def run_coexp(args) -> None:
    require_files("coexp", [("gene BED file (run the bed step)", args.bed)])
    genes = read_bed(args.bed).drop_duplicates("Gene_ID")["Gene_ID"].tolist()
    kind = id_kind(genes)
    rap_msu = load_rap_msu(args.rap_msu) if Path(args.rap_msu).exists() else None
    lengths = read_gene_lengths(args.gene_lengths)
    tables, own_ids = [], None
    if Path(args.expression).exists():
        df, info = load_expression(args.expression, args.metadata, args.expr_transform, kind, rap_msu, lengths,
                                   step="coexp")
        own_ids = info["experiment_ids"]
        dups = duplicate_columns(df.to_numpy(dtype=np.float32))
        if dups:   # the same run listed under several studies would count several times
            drop = {j for j, _ in dups}
            log("coexp", f"{len(dups)} experiment{' is an exact copy' if len(dups) == 1 else 's are exact copies'} "
                         "of another one (the same run listed more than once), left out: " + ", ".join(f"{own_ids[j]} = {own_ids[k]}" for j, k in dups[:6])
                         + (" ..." if len(dups) > 6 else ""))
            keep = [j for j in range(df.shape[1]) if j not in drop]
            df, own_ids = df.iloc[:, keep], [own_ids[j] for j in keep]
        tables.append((Path(args.expression).name, df))
        log("coexp", f"{Path(args.expression).name}: {len(df):,} genes x {df.shape[1]} experiments "
                     f"({info['transform']})")
    for path in [p.strip() for p in str(args.atlas or "").split(",") if p.strip()]:
        if Path(path).exists():
            df, info = load_expression(path, None, "auto", kind, rap_msu, lengths, step="coexp")
            df.columns = [f"{Path(path).stem}: {c}" for c in df.columns]
            tables.append((Path(path).name, df))
            log("coexp", f"atlas {path}: {len(df):,} genes x {df.shape[1]} samples ({info['transform']})")
        elif path != DEFAULT_ATLAS:
            log("coexp", f"WARNING atlas file {path} not found; continuing without it")
    if not tables:
        raise MissingDependency(f"no expression table for co-expression ({args.expression}; --atlas adds others)")
    merged = tables[0][1]
    for _, t in tables[1:]:
        merged = merged.join(t, how="inner")
    merged = merged[merged.index.isin(set(genes))]
    if len(tables) > 1:
        log("coexp", f"{len(merged):,} genes are in all {len(tables)} tables and are used")
    X = merged.to_numpy(dtype=np.float32)
    n_cond = X.shape[1]
    if n_cond < 5:
        raise MissingDependency(f"co-expression needs at least 5 experiments; the expression data has {n_cond}")
    if n_cond < 15:
        log("coexp", f"NOTE only {n_cond} experiments: co-expression from so few is rough; a public expression "
                     "atlas (--atlas) makes it much better")
    expressed = (X.std(axis=1) > 1e-6) & (X.max(axis=1) > 0.5)
    Z = X[expressed] - X[expressed].mean(axis=1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    m = len(Z)
    if m < 20:
        raise MissingDependency(f"only {m} genes vary across the experiments; too few for co-expression")
    k = min(args.coexp_k, m - 1)
    nbr_e, r_e = np.zeros((m, k), dtype=np.int64), np.zeros((m, k), dtype=np.float32)
    prog = Progress("coexp", m, "genes correlated", every=30)
    for b0 in range(0, m, 1024):
        prog.update(done=b0)
        C = Z[b0:b0 + 1024] @ Z.T              # Pearson correlation with every other gene
        rows = np.arange(len(C))
        C[rows, b0 + rows] = -np.inf           # not its own neighbour
        part = np.argpartition(-C, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(C, part, axis=1)
        order = np.argsort(-vals, axis=1)
        nbr_e[b0:b0 + len(C)] = np.take_along_axis(part, order, axis=1)
        r_e[b0:b0 + len(C)] = np.take_along_axis(vals, order, axis=1)
    rows_e = np.flatnonzero(expressed)
    nbr = np.full((len(X), k), -1, dtype=np.int32)
    r = np.zeros((len(X), k), dtype=np.float16)
    nbr[rows_e] = rows_e[nbr_e]
    r[rows_e] = r_e
    feat = Path(args.features_dir)
    feat.mkdir(parents=True, exist_ok=True)
    groups = None
    if own_ids is not None and args.metadata and Path(args.metadata).exists():
        own = tables[0][1].loc[merged.index]
        meta = read_metadata(args.metadata)
        heads = [str(c).strip().lower() for c in meta.columns]
        units = interpret_conditions(args, meta, own_ids) if any(h.startswith(("tissue", "treatment"))
                                                                 for h in heads) else None
        groups = condition_groups(own.to_numpy(dtype=np.float32), own_ids, meta, units)
        if units is not None and len(units) and args.tissue_min_samples > 0:
            tissue_coexpression(args, own.to_numpy(dtype=np.float32), [str(g) for g in merged.index], own_ids, units)
    extra = {}
    if groups is not None:
        t_names, T, r_names, R, table, no_control = groups
        extra = dict(tissue_names=np.array(t_names, dtype=str), tissue_means=T,
                     treatment_names=np.array(r_names, dtype=str), treatment_responses=R)
        save_csv(table, Path(args.out_dir) / "expression_condition_groups.csv")
        log("coexp", f"{len(t_names)} tissues and {len(r_names)} conditions (treated groups minus the control groups "
                     f"of their own batch) -> {Path(args.out_dir) / 'expression_condition_groups.csv'}"
                     + (f"; {no_control} groups marked for use have no control samples left" if no_control else ""))
        if r_names:
            log("coexp", "  conditions: " + ", ".join(r_names[:30]) + (" ..." if len(r_names) > 30 else ""))
    np.savez_compressed(feat / "coexp.npz", gene_ids=np.array([str(g) for g in merged.index], dtype=str),
                        conditions=np.array([str(c) for c in merged.columns], dtype=str), profiles=X,
                        neighbours=nbr, correlation=r, **extra)
    log("coexp", f"{m:,} expressed genes x {n_cond} experiments: {k} closest co-expressed genes each "
                 f"(median r of the closest: {np.median(r_e[:, 0]):.2f}, of the {k}th: {np.median(r_e[:, -1]):.2f}) "
                 f"-> {feat / 'coexp.npz'}")
    update_summary(args.out_dir, "coexp", {"tables": [t for t, _ in tables], "genes": len(X), "expressed_genes": m,
                                           "experiments": n_cond, "neighbours": k})


# --------------------------------------------------------------------------------------------
# co-expression within each tissue: networks, modules, candidate regulators, tissue-specific pairs
# --------------------------------------------------------------------------------------------
#
# Across all samples, co-expression is dominated by which tissue or study a sample comes from. Within
# one tissue, with each study's own average taken out first, it shows the genes that rise and fall
# together across that tissue's treatments, time points and lines. Each tissue with enough samples
# (--tissue-min-samples) gets its own network and modules (groups of genes co-expressed with each
# other). Pairs strong in one tissue and weak in another are listed with transcription factors that
# could explain the difference: on in that tissue, following both genes there, and (when their motif
# is known) with binding sites in both promoters. These are candidates to test, not proof.

def _knn_corr(Z, k, prog=None):
    """Each row's k most correlated other rows (rows of Z centred and of unit length)."""
    m = len(Z)
    k = max(1, min(k, m - 1))
    nbr, r = np.zeros((m, k), dtype=np.int64), np.zeros((m, k), dtype=np.float32)
    for b0 in range(0, m, 1024):
        if prog is not None:
            prog.update(done=b0)
        C = Z[b0:b0 + 1024] @ Z.T              # Pearson correlation with every other gene
        rows = np.arange(len(C))
        C[rows, b0 + rows] = -np.inf           # not its own neighbour
        part = np.argpartition(-C, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(C, part, axis=1)
        order = np.argsort(-vals, axis=1)
        nbr[b0:b0 + len(C)] = np.take_along_axis(part, order, axis=1)
        r[b0:b0 + len(C)] = np.take_along_axis(vals, order, axis=1)
    if prog is not None:
        prog.update(done=m)
    return nbr, r


def _unit_rows(X) -> np.ndarray:
    Z = X - X.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(Z, axis=1, keepdims=True)
    return (Z / np.where(norm > 0, norm, 1.0)).astype(np.float32)


def tissue_profiles(X, exp_ids, tissue_of, batch_of, min_samples) -> dict:
    """{tissue: (columns used, profiles with each batch's own mean taken out, raw profiles, batches)}
    for every tissue with at least min_samples samples in batches of two or more (a batch of one
    sample says nothing once its mean is taken out)."""
    by_t = defaultdict(list)
    for j, e in enumerate(exp_ids):
        if tissue_of.get(e):
            by_t[tissue_of[e]].append(j)
    out = {}
    for t in sorted(by_t, key=lambda t: (-len(by_t[t]), t)):
        batches = defaultdict(list)
        for j in by_t[t]:
            batches[batch_of.get(exp_ids[j], "")].append(j)
        keep = [js for _, js in sorted(batches.items()) if len(js) >= 2]
        used = [j for js in keep for j in js]
        if len(used) < min_samples:
            continue
        raw = np.asarray(X[:, used], dtype=np.float32)
        C = raw.copy()
        pos = 0
        for js in keep:
            C[:, pos:pos + len(js)] -= C[:, pos:pos + len(js)].mean(axis=1, keepdims=True)
            pos += len(js)
        out[t] = (used, C, raw, len(keep))
    return out


def coexpression_modules(nbr, r, resolution=1.0, seed=0, min_size=10) -> np.ndarray:
    """Modules: groups of genes more co-expressed with each other than with the rest (Louvain
    communities of the network of each gene's closest partners, weighted by r). Module number per
    gene, 1 = the largest; 0 = in no module of min_size genes."""
    import networkx as nx
    m, k = nbr.shape
    a, b, w = np.repeat(np.arange(m), k), nbr.ravel(), r.ravel().astype(np.float64)
    ok = (b >= 0) & (w > 0) & (a != b)
    a, b, w = a[ok], b[ok], w[ok]
    key = np.minimum(a, b).astype(np.int64) * m + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    key, w = key[order], w[order]
    uniq, first = np.unique(key, return_index=True)
    lab = np.zeros(m, dtype=np.int32)
    if not len(uniq):
        return lab
    wmax = np.maximum.reduceat(w, first)
    G = nx.Graph()
    G.add_nodes_from(range(m))
    G.add_weighted_edges_from(zip((uniq // m).tolist(), (uniq % m).tolist(), wmax.tolist()))
    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    comms = sorted((sorted(c) for c in comms if len(c) >= min_size), key=lambda c: (-len(c), c[0]))
    for i, c in enumerate(comms, 1):
        lab[c] = i
    return lab


MODULE_MIN_KME = 0.5   # a gene belongs to a module only if it follows the module's pattern at least this well


def _renumber(lab, min_size) -> np.ndarray:
    """Module numbers 1, 2, ... by size; modules smaller than min_size dissolved (0)."""
    sizes = Counter(int(x) for x in lab if x > 0)
    keep = sorted((m for m, c in sizes.items() if c >= min_size), key=lambda m: (-sizes[m], m))
    new = {m: i for i, m in enumerate(keep, 1)}
    return np.array([new.get(int(x), 0) for x in lab], dtype=np.int32)


def module_eigengenes(Z, lab):
    """Each module's main pattern (first principal component of its genes' profiles, signed to follow
    their mean) and each gene's correlation with its module's pattern (kME: 1 = at the module's core)."""
    E, kme = {}, np.full(len(Z), np.nan, dtype=np.float32)
    for mod in range(1, int(lab.max()) + 1 if len(lab) else 1):
        idx = np.flatnonzero(lab == mod)
        if len(idx) < 2:
            continue
        M = Z[idx]
        e = np.linalg.svd(M, full_matrices=False)[2][0]
        if e @ M.mean(axis=0) < 0:
            e = -e
        e = (e / max(np.linalg.norm(e), 1e-12)).astype(np.float32)
        E[mod] = e
        kme[idx] = M @ e
    return E, kme


def _pattern_of(Zrows):
    """Main pattern of a set of unit-length centred profiles (None if fewer than two)."""
    if len(Zrows) < 2:
        return None
    e = np.linalg.svd(Zrows, full_matrices=False)[2][0]
    if e @ Zrows.mean(axis=0) < 0:
        e = -e
    return (e / max(np.linalg.norm(e), 1e-12)).astype(np.float32)


def _mean_pair_r(Zrows) -> float:
    """Mean correlation over all pairs of unit-length centred profiles."""
    n = len(Zrows)
    if n < 2:
        return float("nan")
    s = Zrows.sum(axis=0)
    return float((s @ s - n) / (n * (n - 1)))


def _bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    p = np.asarray(p, dtype=float)
    if not len(p):
        return p
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q, 1.0)
    return out


def tf_candidates(args, gene_ids):
    """Transcription factors on the gene list: PlantTFDB's (with family) and genes whose MSU GO slim
    says transcription factor; and, for TFs with a known motif, which genes have a strong site of it
    (near the TSS when the promoter was split). Returns ({gene index: family}, {gene index: genes with
    a site (bool)}, what 'site' means)."""
    feat = Path(args.features_dir)
    gi = {g: i for i, g in enumerate(gene_ids)}
    fam, site_of, where = {}, {}, ""
    mh = feat / "motif_hits.npz"
    if mh.exists():
        with np.load(mh, allow_pickle=False) as z:
            ids = [str(x) for x in z["gene_ids"]]
            tfg = [str(s) for s in z["motif_tf_genes"]] if "motif_tf_genes" in z.files else []
            if "tf_family_genes" in z.files:
                for g, f in zip(z["tf_family_genes"], z["tf_family_names"]):
                    if str(g) in gi:
                        fam[gi[str(g)]] = str(f) or "TF"
            cols = defaultdict(list)
            for m, gs in enumerate(tfg):
                for g in gs.split(";"):
                    if g in gi:
                        cols[gi[g]].append(m)
            if cols:
                key = "counts_strong_near" if "counts_strong_near" in z.files else "counts_strong"
                where = "near the TSS" if key.endswith("near") else "in the promoter"
                used = sorted({m for ms in cols.values() for m in ms})
                S = z[key][:, used] > 0
                row = np.array([gi.get(g, -1) for g in ids])
                ok = row >= 0
                Sg = np.zeros((len(gene_ids), len(used)), dtype=bool)
                Sg[row[ok]] = S[ok]
                at = {m: j for j, m in enumerate(used)}
                for t, ms in cols.items():
                    site_of[t] = Sg[:, [at[m] for m in ms]].any(axis=1)
                    fam.setdefault(t, "TF")
    if getattr(args, "go_slim", "") and Path(args.go_slim).exists():
        terms, names, _ = load_go_slim(args.go_slim)
        tf_terms = {t for t, (_, nm) in names.items() if "transcription factor" in nm.lower()} | {"GO:0003700"}
        for g, ts in terms.items():
            if g in gi and ts & tf_terms:
                fam.setdefault(gi[g], "TF (GO slim)")
    return fam, site_of, where


def tissue_coexpression(args, X, gene_ids, exp_ids, units) -> dict:
    """Per-tissue networks, modules, candidate regulators and tissue-specific pairs (see above).
    X: genes x experiments (the user's table, log scale), on gene_ids x exp_ids."""
    feat, out = Path(args.features_dir), Path(args.out_dir)
    tissue_of, batch_of = {}, {}
    for u in units.to_dict("records"):
        for e in u["samples"]:
            tissue_of[e], batch_of[e] = (u["Tissue"] or ""), u["Batch"]
    prof = tissue_profiles(X, exp_ids, tissue_of, batch_of, args.tissue_min_samples)
    counts = Counter(t for e, t in tissue_of.items() if t and e in set(exp_ids))
    small = [f"{t} ({counts[t]})" for t in sorted(counts, key=lambda t: (-counts[t], t)) if t not in prof]
    if not prof:
        log("coexp", f"no tissue has {args.tissue_min_samples}+ samples in studies of two or more samples, so "
                     "there are no per-tissue networks (--tissue-min-samples)")
        return {}
    log("coexp", "per-tissue co-expression (each study's own average taken out first): "
                 + ", ".join(f"{t} {len(v[0])} samples in {v[3]} {'study' if v[3] == 1 else 'studies'}"
                             for t, v in prof.items())
                 + (f"; too few samples for a network of their own: {', '.join(small)}" if small else ""))
    n, k, tissues = len(gene_ids), args.coexp_k, list(prof)
    sym = _symbol_lookup(out)
    name = lambda i: f"{sym.get(gene_ids[i], '') or gene_ids[i]}"
    Z, ex, means, nets, labs, kmes, eigs, dfs = {}, {}, {}, {}, {}, {}, {}, {}
    try:
        import networkx  # noqa: F401  (modules)
        have_nx = True
    except ImportError:
        have_nx = False
        log("coexp", "WARNING networkx is not installed: no modules (pip install networkx)")
    for t in tissues:
        used, C, raw, nb_ = prof[t]
        e_t = (raw.max(axis=1) > 0.5) & (C.std(axis=1) > 1e-6)
        idx = np.flatnonzero(e_t)
        Zt = np.zeros(C.shape, dtype=np.float32)
        Zt[idx] = _unit_rows(C[idx])
        Z[t], ex[t], means[t], dfs[t] = Zt, e_t, raw.mean(axis=1), len(used) - nb_
        if len(idx) < 20:
            continue
        prog = Progress("coexp", len(idx), f"{t} genes correlated", every=60)
        nb_t, r_t = _knn_corr(Zt[idx], k, prog)
        nbr = np.full((n, nb_t.shape[1]), -1, dtype=np.int32)
        rr = np.zeros((n, nb_t.shape[1]), dtype=np.float32)
        nbr[idx], rr[idx] = idx[nb_t], r_t
        lab, kme = np.zeros(n, dtype=np.int32), np.full(n, np.nan, dtype=np.float32)
        E, r_floor = {}, float("nan")
        if have_nx:
            # links weaker than a gene's best partner by chance are left out, so genes without real partners
            # stay out of the modules instead of being lumped into one
            r_floor = float(min(0.9, np.sqrt(2 * np.log(max(len(idx), 2))) / np.sqrt(max(dfs[t] - 1, 1))))
            lab_e = coexpression_modules(nb_t, np.where(r_t >= r_floor, r_t, 0.0), args.module_resolution,
                                         args.seed, args.module_min_size)
            E, kme_e = module_eigengenes(Zt[idx], lab_e)
            lab_e[(lab_e > 0) & ~(kme_e >= MODULE_MIN_KME)] = 0       # weak members: in no module
            lab_e = _renumber(lab_e, args.module_min_size)
            E, kme_e = module_eigengenes(Zt[idx], lab_e)
            lab[idx], kme[idx] = lab_e, kme_e
        nets[t], labs[t], kmes[t], eigs[t] = (nbr, rr), lab, kme, E
        log("coexp", f"  {t}: {len(idx):,} expressed genes; median r of the closest partner {np.median(r_t[:, 0]):.2f}, "
                     f"of the {nb_t.shape[1]}th {np.median(r_t[:, -1]):.2f}; {int(lab.max())} modules of "
                     f"{args.module_min_size}+ genes ({int((lab > 0).sum()):,} genes in one; links r >= {r_floor:.2f}, "
                     f"members follow their module at r >= {MODULE_MIN_KME})")
    tissues = [t for t in tissues if t in nets]
    if not tissues:
        return {}
    arrays = {"tissues": np.array(tissues, dtype=str), "gene_ids": np.array([str(g) for g in gene_ids], dtype=str)}
    for ti, t in enumerate(tissues):
        arrays.update({f"neighbours_{ti}": nets[t][0], f"correlation_{ti}": nets[t][1].astype(np.float16),
                       f"expressed_{ti}": ex[t], f"module_{ti}": labs[t], f"kme_{ti}": kmes[t].astype(np.float16),
                       f"samples_{ti}": np.array(len(prof[t][0])), f"df_{ti}": np.array(dfs[t])})
    np.savez_compressed(feat / "coexp_tissues.npz", **arrays)

    return analyse_tissue_modules(args, gene_ids, tissues, Z, ex, means, dfs, nets, labs, kmes, eigs)


def analyse_tissue_modules(args, gene_ids, tissues, Z, ex, means, dfs, nets, labs, kmes, eigs, summary=True,
                           full_dir=None) -> dict:
    """Modules, candidate regulators and tissue-specific pairs from the per-tissue networks: the summary
    tables (summary=True) and, with full_dir, every test and pair behind them (the export step)."""
    out = Path(args.out_dir)
    n = len(gene_ids)
    sym = _symbol_lookup(out)
    name = lambda i: f"{sym.get(gene_ids[i], '') or gene_ids[i]}"
    # known functions of each module (descriptive only: the model uses its own fold-wise counts)
    labels = _read_out(out / "function_labels.csv")
    cat_cols = [c for c in labels.columns if c not in ("MSU_ID", "Symbols", "First_paper_year", "N_keywords",
                                                       "Categories", "Found_only_by_language_model")] \
        if labels is not None else []
    gi = {g: i for i, g in enumerate(gene_ids)}
    studied = np.zeros(n, dtype=bool)
    Y = np.zeros((n, len(cat_cols)), dtype=bool)
    if labels is not None:
        rows_l = [gi.get(g, -1) for g in labels["MSU_ID"]]
        ok_l = np.array([r_ >= 0 for r_ in rows_l])
        rl = np.array(rows_l)[ok_l]
        studied[rl] = True
        if cat_cols:
            Y[rl] = labels.loc[ok_l, cat_cols].astype(int).to_numpy() > 0
    from scipy.stats import hypergeom
    fam, site_of, where = tf_candidates(args, gene_ids)
    tf_all = np.array(sorted(fam), dtype=np.int64)
    sites_t = sorted(site_of)
    H = np.vstack([site_of[t] for t in sites_t]) if sites_t else np.zeros((0, n), dtype=bool)
    tf_word = lambda i: f"{name(i)} ({gene_ids[i]}, {fam.get(i, 'TF')})" if sym.get(gene_ids[i]) \
        else f"{gene_ids[i]} ({fam.get(i, 'TF')})"

    module_rows = []
    full_members, full_func, full_regs = [], [], []    # every member / test (export: full_dir)
    for t in tissues:
        lab, E, Zt, e_t = labs[t], eigs[t], Z[t], ex[t]
        if not E:
            continue
        others = [u for u in tissues if u != t]
        tests = []                                   # (module, TF, sites in module, size, fold, p, r)
        tf_ex = np.array([i for i in sites_t if e_t[i]], dtype=np.int64)
        Hh = H[[sites_t.index(i) for i in tf_ex]] if len(tf_ex) else np.zeros((0, n), dtype=bool)
        N = int(e_t.sum())                           # background: the genes expressed in this tissue
        A = Hh[:, e_t].sum(axis=1)
        Nst, Kst = int((studied & e_t).sum()), Y[studied & e_t].sum(axis=0)
        for mod, e in E.items():
            members = np.flatnonzero(lab == mod)
            if len(members) >= 15 and len(tf_ex):
                a = Hh[:, members].sum(axis=1)
                p = hypergeom.sf(a - 1, N, A, len(members))
                fold = (a / len(members)) / np.maximum(A / max(N, 1), 1e-9)
                r_tf = Zt[tf_ex] @ e
                for j in range(len(tf_ex)):
                    tests.append((mod, j, int(a[j]), len(members), float(fold[j]), float(p[j]), float(r_tf[j])))
        q = _bh([x[5] for x in tests])
        regs = defaultdict(list)
        for (mod, j, a, nm, fold, p, r_), qv in zip(tests, q):
            if qv <= 0.05 and fold >= 1.5 and a >= 5 and abs(r_) >= 0.4:
                regs[mod].append((abs(r_) * min(fold, 4.0), int(tf_ex[j]), fold, qv, r_))
        if full_dir is not None and tests:
            pattern_in = {}                              # (module, other tissue) -> the module's pattern there
            for (mod, j, a, nm, fold, p, r_), qv in zip(tests, q):
                i = int(tf_ex[j])
                row = {"Tissue": t, "Module": f"{t}-M{mod}", "TF_gene": gene_ids[i], "TF_symbol": sym.get(gene_ids[i], ""),
                       "TF_family": fam.get(i, ""), "Module_genes_with_site": a, "Module_genes": nm,
                       "Expressed_genes_with_site": int(A[j]), "Expressed_genes": N, "Fold": round(fold, 3),
                       "P": p, "FDR": qv, "r_with_module": round(r_, 3)}
                for u in [u for u in tissues if u != t]:
                    if (mod, u) not in pattern_in:
                        members_ = np.flatnonzero(lab == mod)
                        pattern_in[(mod, u)] = _pattern_of(Z[u][members_[ex[u][members_]]])
                    pu = pattern_in[(mod, u)]
                    row[f"r_with_module_in_{u}"] = round(float(Z[u][i] @ pu), 3) if pu is not None and ex[u][i] else ""
                full_regs.append(row)
        tf_in = tf_all[e_t[tf_all]] if len(tf_all) else tf_all
        for mod, e in E.items():
            members = np.flatnonzero(lab == mod)
            kme = kmes[t][members]
            hubs = members[np.argsort(-np.nan_to_num(kme, nan=-2))[:5]]
            own_r = _mean_pair_r(Zt[members])
            held, held_vals = [], []
            for u in others:
                mu = members[ex[u][members]]
                ru = _mean_pair_r(Z[u][mu]) if len(mu) >= 2 else float("nan")
                held_vals.append(ru)
                held.append(f"{u} {ru:.2f} ({100 * len(mu) / len(members):.0f}% expressed)" if np.isfinite(ru)
                            else f"{u} - ({100 * len(mu) / len(members):.0f}% expressed)")
            st = members[studied[members]]
            enr = []
            if full_dir is not None:
                for i in members:
                    full_members.append({"Tissue": t, "Module": f"{t}-M{mod}", "MSU_ID": gene_ids[i],
                                         "Symbol": sym.get(gene_ids[i], ""), "kME": round(float(kmes[t][i]), 3),
                                         "Studied": "yes" if studied[i] else "no",
                                         "Known_for": "; ".join(cat_cols[c] for c in np.flatnonzero(Y[i])),
                                         "TF_family": fam.get(int(i), "")})
            if len(st) >= 3 and cat_cols:
                kk = Y[st].sum(axis=0)
                pv = hypergeom.sf(kk - 1, Nst, Kst, len(st))
                if full_dir is not None:
                    for c in range(len(cat_cols)):
                        full_func.append({"Tissue": t, "Module": f"{t}-M{mod}", "Category": cat_cols[c],
                                          "Module_genes": len(members), "Studied_members": len(st),
                                          "Known_members": int(kk[c]), "Studied_expressed": Nst,
                                          "Known_expressed": int(Kst[c]),
                                          "Fold": round(float((kk[c] / len(st)) / max(Kst[c] / max(Nst, 1), 1e-9)), 3),
                                          "P": float(pv[c])})
                for c in np.argsort(pv)[:3]:
                    if kk[c] >= 3 and pv[c] <= 0.01:
                        enr.append(f"{cat_cols[c]} {int(kk[c])}/{len(st)} studied "
                                   f"({(kk[c] / len(st)) / max(Kst[c] / max(Nst, 1), 1e-9):.1f}x, p {pv[c]:.0e})")
            best = sorted(regs.get(mod, []), reverse=True)[:3]
            reg_txt = []
            for _, i, fold, qv, r_ in best:
                elsewhere = []
                for u in others:
                    pu = _pattern_of(Z[u][members[ex[u][members]]]) if ex[u][i] else None
                    elsewhere.append(f"{u} r={float(Z[u][i] @ pu):.2f}" if pu is not None else f"{u} -")
                reg_txt.append(f"{tf_word(i)}: sites {where} {fold:.1f}x (FDR {qv:.0e}), follows the module "
                               f"r={r_:.2f}; " + ", ".join(elsewhere))
            follow = []
            if len(tf_in):
                rr_ = Zt[tf_in] @ e
                for j in np.argsort(-np.abs(rr_))[:3]:
                    if abs(rr_[j]) >= 0.8:
                        follow.append(f"{tf_word(int(tf_in[j]))} r={rr_[j]:.2f}")
            specific = bool(np.isfinite(own_r) and all((not np.isfinite(v)) or v < 0.5 * own_r for v in held_vals))
            module_rows.append({
                "Tissue": t, "Module": f"{t}-M{mod}", "Genes": len(members), "Studied_genes": len(st),
                "Mean_r_within": round(own_r, 3),
                "Hub_genes": "; ".join(f"{name(i)} ({kmes[t][i]:.2f})" for i in hubs),
                "Known_functions_enriched": "; ".join(enr),
                "Candidate_regulators": " | ".join(reg_txt),
                "TFs_following_the_module": "; ".join(follow),
                "Held_in_other_tissues": "; ".join(held), "Specific_to_this_tissue": "yes" if specific else "no"})
    if full_dir is not None:
        save_csv(pd.DataFrame(full_members), Path(full_dir) / "coexpression_module_members.csv")
        ff = pd.DataFrame(full_func)
        if len(ff):
            ff["FDR"] = np.concatenate([_bh(ff.loc[ff["Tissue"] == t, "P"].to_numpy()) for t in ff["Tissue"].unique()])
        save_csv(ff, Path(full_dir) / "coexpression_module_function_tests.csv")
        save_csv(pd.DataFrame(full_regs), Path(full_dir) / "coexpression_regulator_tests.csv")
    if summary:
        save_csv(pd.DataFrame(module_rows, columns=["Tissue", "Module", "Genes", "Studied_genes", "Mean_r_within",
                                                    "Hub_genes", "Known_functions_enriched", "Candidate_regulators",
                                                    "TFs_following_the_module", "Held_in_other_tissues",
                                                    "Specific_to_this_tissue"]),
                 out / "coexpression_modules.csv")
    n_reg = sum(1 for r_ in module_rows if r_["Candidate_regulators"])
    n_spec = sum(1 for r_ in module_rows if r_["Specific_to_this_tissue"] == "yes")
    if summary:
        log("coexp", f"{len(module_rows):,} modules in {len(tissues)} tissues: {n_spec:,} "
                     f"{'holds' if n_spec == 1 else 'hold'} together in that tissue only, {n_reg:,} "
                     f"{'has' if n_reg == 1 else 'have'} candidate regulator TFs (binding sites {where or '-'} + "
                     f"following the module) -> {out / 'coexpression_modules.csv'}")

    # each gene: its module and closest partners in every tissue, and how much its partners change
    gene_rows = []
    sets = {t: [set(row[row >= 0].tolist()) for row in nets[t][0]] for t in tissues}
    for i in range(n):
        if not any(ex[t][i] for t in tissues):
            continue
        row = {"MSU_ID": gene_ids[i], "Gene_symbol": sym.get(gene_ids[i], "")}
        best_t, best_v = "", -1.0
        for t in tissues:
            nb, rr = nets[t]
            m_ = int(labs[t][i])
            row[f"{t}_module"] = f"{t}-M{m_}" if m_ > 0 else ""
            row[f"{t}_kME"] = "" if not np.isfinite(kmes[t][i]) else round(float(kmes[t][i]), 2)
            top = [(float(rr[i, j]), int(nb[i, j])) for j in range(nb.shape[1]) if nb[i, j] >= 0][:3]
            row[f"{t}_closest"] = "; ".join(f"{name(j)} {v:.2f}" for v, j in top)
            if ex[t][i] and nb[i, 0] >= 0:
                v = float(np.mean(rr[i, :10]))
                if v > best_v:
                    best_t, best_v = t, v
        jac = [len(sets[a][i] & sets[b][i]) / max(1, len(sets[a][i] | sets[b][i]))
               for x, a in enumerate(tissues) for b in tissues[x + 1:] if sets[a][i] and sets[b][i]]
        row["Partners_shared_between_tissues"] = round(float(np.mean(jac)), 3) if jac else ""
        row["Strongest_coexpression_in"] = best_t
        gene_rows.append(row)
    if summary:
        save_csv(pd.DataFrame(gene_rows), out / "gene_modules.csv")

    # pairs strong in one tissue and weak in another, with TFs that could explain the difference
    if len(tissues) >= 2:
        lo, hi = [], []
        for t in tissues:
            nb = nets[t][0]
            a = np.repeat(np.arange(n), nb.shape[1])
            b = nb.ravel().astype(np.int64)
            ok = b >= 0
            lo.append(np.minimum(a[ok], b[ok]))
            hi.append(np.maximum(a[ok], b[ok]))
        key = np.unique(np.concatenate(lo).astype(np.int64) * n + np.concatenate(hi))
        pa, pb = key // n, key % n
        R = np.full((len(key), len(tissues)), np.nan, dtype=np.float32)
        for ti, t in enumerate(tissues):
            both = ex[t][pa] & ex[t][pb]
            w_ = np.flatnonzero(both)
            for c0 in range(0, len(w_), 200_000):
                c = w_[c0:c0 + 200_000]
                R[c, ti] = np.einsum("ij,ij->i", Z[t][pa[c]], Z[t][pb[c]])
        n_ok = np.isfinite(R).sum(axis=1)
        sel = np.flatnonzero(n_ok >= 2)
        Rs = R[sel]
        strong = np.nanargmax(np.where(np.isfinite(Rs), Rs, -np.inf), axis=1)
        weak = np.nanargmin(np.where(np.isfinite(Rs), Rs, np.inf), axis=1)
        r_s, r_w = Rs[np.arange(len(sel)), strong], Rs[np.arange(len(sel)), weak]
        df = np.array([dfs[t] for t in tissues], dtype=float)
        se = np.sqrt(1 / np.maximum(df[strong] - 3, 1) + 1 / np.maximum(df[weak] - 3, 1))
        score = (np.arctanh(np.clip(r_s, -0.999, 0.999)) - np.arctanh(np.clip(r_w, -0.999, 0.999))) / se
        keep = (r_s >= args.diff_min_r) & (r_w <= args.diff_max_r)
        cand = np.flatnonzero(keep)
        cand = cand[np.argsort(-score[cand])]
        if full_dir is not None:                     # every pair past the thresholds, not only the clearest
            fa, fb_ = pa[sel[cand]], pb[sel[cand]]
            allp = pd.DataFrame({"Gene_A": [gene_ids[i] for i in fa], "Symbol_A": [sym.get(gene_ids[i], "") for i in fa],
                                 "Gene_B": [gene_ids[i] for i in fb_], "Symbol_B": [sym.get(gene_ids[i], "") for i in fb_]})
            for ti, t in enumerate(tissues):
                allp[f"r_{t}"] = np.round(Rs[cand, ti], 3)
            allp["Strong_in"] = [tissues[k] for k in strong[cand]]
            allp["Weak_in"] = [tissues[k] for k in weak[cand]]
            allp["Difference_score"] = np.round(score[cand], 3)
            _tsv_gz(allp, Path(full_dir) / "differential_coexpression_all.tsv.gz")
        cand = cand[:args.diff_pairs]
        regs_txt = [""] * len(cand)
        reg_rows = []
        tf_list = tf_all
        if len(tf_list) and len(cand):
            for ti, t in enumerate(tissues):
                rows_t = [x for x, c in enumerate(cand) if strong[c] == ti]
                if not rows_t:
                    continue
                tf_t = tf_list[ex[t][tf_list]]
                if not len(tf_t):
                    continue
                Zt = Z[t]
                for c0 in range(0, len(rows_t), 2000):
                    chunk = rows_t[c0:c0 + 2000]
                    ia, ib = pa[sel[cand[chunk]]], pb[sel[cand[chunk]]]
                    ra, rb = Zt[tf_t] @ Zt[ia].T, Zt[tf_t] @ Zt[ib].T          # TFs x pairs
                    sgn = np.sign(ra + rb)
                    s_a = np.minimum(ra * sgn, rb * sgn)                      # follows both, same way
                    for x, row_i in enumerate(chunk):
                        c = cand[row_i]
                        u = tissues[weak[c]]
                        good = np.flatnonzero(s_a[:, x] >= 0.5)
                        found = []
                        for j in good[np.argsort(-s_a[good, x])]:
                            tf = int(tf_t[j])
                            if tf in (ia[x], ib[x]):
                                continue
                            off = not ex[u][tf]
                            if not off:
                                s_u = min(float(Z[u][tf] @ Z[u][ia[x]]) * sgn[j, x],
                                          float(Z[u][tf] @ Z[u][ib[x]]) * sgn[j, x])
                                higher = float(means[t][tf] - means[u][tf])
                                if s_u > 0.3 and higher < 1.0:
                                    continue
                            bind = tf in site_of and site_of[tf][ia[x]] and site_of[tf][ib[x]]
                            if len(found) < 3:
                                found.append(f"{tf_word(tf)} r={s_a[j, x] * sgn[j, x]:.2f} in {t}"
                                             + (f", not expressed in {u}" if off else
                                                f", {means[t][tf] - means[u][tf]:+.1f} vs {u}")
                                             + (f", sites {where} of both" if bind else ""))
                            if full_dir is not None:
                                reg_rows.append({"Gene_A": gene_ids[ia[x]], "Gene_B": gene_ids[ib[x]], "Strong_in": t,
                                                 "Weak_in": u, "TF_gene": gene_ids[tf], "TF_symbol": sym.get(gene_ids[tf], ""),
                                                 "TF_family": fam.get(tf, ""),
                                                 "r_TF_A": round(float(ra[j, x]), 3), "r_TF_B": round(float(rb[j, x]), 3),
                                                 "TF_expressed_in_weak_tissue": "no" if off else "yes",
                                                 "TF_level_difference": round(float(means[t][tf] - means[u][tf]), 3),
                                                 "Sites_in_both_promoters": "yes" if bind else
                                                 ("no" if tf in site_of else "no motif known")})
                            elif len(found) == 3:
                                break
                        regs_txt[row_i] = " | ".join(found)
        pair_rows = []
        for x, c in enumerate(cand):
            i, j = int(pa[sel[c]]), int(pb[sel[c]])
            row = {"Gene_A": gene_ids[i], "Symbol_A": sym.get(gene_ids[i], ""),
                   "Gene_B": gene_ids[j], "Symbol_B": sym.get(gene_ids[j], "")}
            for ti, t in enumerate(tissues):
                v = Rs[c, ti]
                row[f"r_{t}"] = "" if not np.isfinite(v) else round(float(v), 2)
            row.update({"Strong_in": tissues[strong[c]], "Weak_in": tissues[weak[c]],
                        "Difference_score": round(float(score[c]), 2), "Candidate_regulators": regs_txt[x]})
            pair_rows.append(row)
        if full_dir is not None:
            _tsv_gz(pd.DataFrame(reg_rows, columns=["Gene_A", "Gene_B", "Strong_in", "Weak_in", "TF_gene", "TF_symbol",
                                                    "TF_family", "r_TF_A", "r_TF_B", "TF_expressed_in_weak_tissue",
                                                    "TF_level_difference", "Sites_in_both_promoters"]),
                    Path(full_dir) / "differential_coexpression_regulators.tsv.gz")
        if summary:
            save_csv(pd.DataFrame(pair_rows), out / "differential_coexpression.csv")
            log("coexp", f"{int(keep.sum()):,} gene pairs co-expressed at r >= {args.diff_min_r} in one tissue and <= "
                         f"{args.diff_max_r} in another; the {len(pair_rows):,} clearest, with candidate regulator TFs "
                         f"({sum(1 for t in regs_txt if t):,} pairs have one) -> {out / 'differential_coexpression.csv'}")
    return {"tissues": tissues, "modules": len(module_rows)}


def _symbol_lookup(out) -> dict:
    """MSU ID -> first gene symbol (funRiceGenes), for readable tables."""
    funrice = _read_out(Path(out) / "funricegenes_by_gene.csv")
    if funrice is None:
        return {}
    return {g: s.split(";")[0].strip() for g, s in zip(funrice["MSU_ID"], funrice["Gene_symbols"]) if s}


# --------------------------------------------------------------------------------------------
# more about each gene: RAP-DB annotation, MSU GO slim, gene structure, protein signals, position
# --------------------------------------------------------------------------------------------
#
# Only what is computed from sequence or homology goes into the function model (GO slim from
# Arabidopsis homologs, KEGG from orthology, exon/intron structure, protein signals, chromosome
# neighbours). RAP-DB/MSU description text is shown in the output only: for studied genes it often
# repeats what the papers found, so a model trained on it would copy the answer.

def _gff_attributes(text) -> dict:
    from urllib.parse import unquote
    out = {}
    for part in str(text).strip().split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = unquote(v.strip())
    return out


def _gff_lines(path):
    """Lines of a GFF file (plain or gzipped), or of every file inside a tar / tar.gz archive such as
    RAP-DB's IRGSP-1.0_representative_<date>.tar.gz."""
    try:
        is_tar = tarfile.is_tarfile(path)
    except Exception:
        is_tar = False
    if is_tar:
        with tarfile.open(path, "r:*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                for raw in fh:
                    yield raw.decode("utf-8", "replace")
        return
    with open_text(path) as fh:
        yield from fh


def load_rap_annotation(path) -> pd.DataFrame:
    """RAP-DB annotation GFF lines (also inside the representative-annotation archive): per RAP gene its
    description (Note), gene symbols and names (any '... Symbol ...' / '... Gene Name ...' field),
    GO terms and position."""
    desc, gene_note, syms, names, gos, pos = {}, {}, defaultdict(dict), defaultdict(dict), defaultdict(set), {}
    for line in _gff_lines(path):
        if line.startswith("#"):
            continue
        p = line.rstrip("\r\n").split("\t")
        if len(p) < 9:
            continue
        attrs = _gff_attributes(p[8])
        ref = " ".join(attrs.get(k, "") for k in ("Locus_id", "ID", "Parent", "Name"))
        m = RAP_GENE_RE.search(ref)
        if m:
            g = m.group(0)
        else:
            tx = RAP_TX_RE.search(ref)
            if not tx:
                continue
            g = f"{tx.group(1)}g{tx.group(2)}"
        if p[2] == "gene" and g not in pos:
            try:
                pos[g] = (p[0], int(p[3]), int(p[4]), p[6])
            except ValueError:
                pass
        note = re.sub(r"\s*\((?:Os\d{2}t\d{7}-\d+[,\s]*)+\)\s*$", "", attrs.get("Note", "")).strip()
        if note:
            (gene_note if p[2] == "gene" else desc).setdefault(g, note)
        for k, v in attrs.items():
            kl = k.lower()
            if "symbol" in kl:
                for x in re.split(r"[,;]\s*", v):
                    if x.strip() and not _LOCUS_LIKE.match(x.strip()):
                        syms[g][x.strip()] = None
            elif "gene name" in kl:
                for x in re.split(r"[;]\s*|,\s(?=[A-Z])", v):
                    if x.strip():
                        names[g][x.strip()] = None
            if kl.startswith("go") or kl == "ontology_term":
                gos[g].update(re.findall(r"GO:\d{7}", v))
    genes = sorted(set(desc) | set(gene_note) | set(syms) | set(names) | set(gos) | set(pos))
    rows = [{"RAP_ID": g, "Description": gene_note.get(g) or desc.get(g, ""),
             "Symbols": "; ".join(syms[g]), "Names": "; ".join(names[g]), "GO": "; ".join(sorted(gos[g])),
             "Chrom": pos.get(g, ("", 0, 0, ""))[0], "Start": pos.get(g, ("", 0, 0, ""))[1],
             "End": pos.get(g, ("", 0, 0, ""))[2]} for g in genes]
    return pd.DataFrame(rows, columns=["RAP_ID", "Description", "Symbols", "Names", "GO", "Chrom", "Start", "End"])


def rap_annotation_table(args):
    """load_rap_annotation, cached in FEATURES_DIR/rap_annotation.tsv (the archive is large)."""
    path = getattr(args, "rap_annotation", "")
    if not path or not Path(path).exists():
        return None
    feat = Path(args.features_dir)
    cache, meta_p = feat / "rap_annotation.tsv", feat / "rap_annotation.json"
    st = Path(path).stat()
    stamp = f"{Path(path).resolve()}|{st.st_size}|{int(st.st_mtime)}"
    if cache.exists() and meta_p.exists() and json.loads(meta_p.read_text()).get("source") == stamp:
        return pd.read_csv(cache, sep="\t", dtype=str, keep_default_na=False)
    table = load_rap_annotation(path).astype(str)
    feat.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache, sep="\t", index=False)
    meta_p.write_text(json.dumps({"source": stamp}), encoding="utf-8")
    log("annotation", f"RAP-DB annotation: {len(table):,} genes ({int((table['Symbols'] != '').sum()):,} with gene "
                      f"symbols, {int((table['GO'] != '').sum()):,} with GO terms) from {path}")
    return table


def load_go_slim(path) -> tuple:
    """MSU GO slim ('LOC_Os01g01010.1  GO:0030234  F  enzyme regulator activity  IEA  TAIR:AT3G59570'):
    {gene: set(GO)}, {GO: (aspect, name)}, {gene: set(Arabidopsis homologs)}. Assigned from Arabidopsis
    homologs (IEA), so it is not a copy of what rice papers found."""
    terms, names, homologs = defaultdict(set), {}, defaultdict(set)
    with open_text(path) as fh:
        for line in fh:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 2 or not p[1].startswith("GO:"):
                continue
            g = gene_level_id(p[0])
            terms[g].add(p[1])
            if len(p) >= 4 and p[1] not in names:
                names[p[1]] = (p[2], p[3])
            if len(p) >= 6:
                homologs[g].update(re.findall(r"AT[1-5CM]G\d{5}", p[5].upper()))
    return terms, names, homologs


def gene_structure(gff_path) -> pd.DataFrame:
    """Per MSU gene, from the GFF3: transcripts, and for the transcript with the longest CDS: exons,
    CDS length, genomic span, mean intron length, 5' and 3' UTR length."""
    span, tx_of, exons, cds, utr5, utr3 = {}, defaultdict(list), defaultdict(list), defaultdict(int), \
        defaultdict(int), defaultdict(int)
    with open_text(gff_path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 9:
                continue
            kind = p[2]
            if kind not in ("gene", "mRNA", "transcript", "exon", "CDS", "five_prime_UTR", "three_prime_UTR"):
                continue
            attrs = _gff_attributes(p[8])
            try:
                a, b = int(p[3]), int(p[4])
            except ValueError:
                continue
            if kind == "gene":
                span[attrs.get("ID", "")] = b - a + 1
            elif kind in ("mRNA", "transcript"):
                tx_of[gene_level_id(attrs.get("Parent", attrs.get("ID", "")))].append(attrs.get("ID", ""))
            else:
                for parent in attrs.get("Parent", "").split(","):
                    if kind == "exon":
                        exons[parent].append((a, b))
                    elif kind == "CDS":
                        cds[parent] += b - a + 1
                    elif kind == "five_prime_UTR":
                        utr5[parent] += b - a + 1
                    else:
                        utr3[parent] += b - a + 1
    rows = []
    for g, txs in tx_of.items():
        best = max(txs, key=lambda t: (cds.get(t, 0), sum(e - s + 1 for s, e in exons.get(t, []))))
        ex = sorted(exons.get(best, []))
        introns = [ex[k + 1][0] - ex[k][1] - 1 for k in range(len(ex) - 1)]
        rows.append({"Gene": g, "Transcripts": len(txs), "Exons": len(ex), "CDS_length": cds.get(best, 0),
                     "Gene_span": span.get(g, (ex[-1][1] - ex[0][0] + 1) if ex else 0),
                     "Mean_intron": float(np.mean(introns)) if introns else 0.0,
                     "UTR5": utr5.get(best, 0), "UTR3": utr3.get(best, 0)})
    return pd.DataFrame(rows, columns=["Gene", "Transcripts", "Exons", "CDS_length", "Gene_span", "Mean_intron",
                                       "UTR5", "UTR3"])


_KYTE_DOOLITTLE = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2,
                   "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
                   "Y": -1.3, "V": 4.2}
PROTEIN_SIGNAL_COLUMNS = ["protein: length", "protein: mean hydropathy", "protein: transmembrane segments",
                          "protein: signal-peptide-like start", "protein: EAR motifs (LxLxL, DLNxxP)",
                          "protein: nuclear-signal-like basic stretches", "protein: ER-retention end (K/HDEL)",
                          "protein: start S+T share", "protein: start D+E share"]


def protein_signals(seq: str) -> list:
    """Simple sequence signals: transmembrane segments (19-residue windows of mean hydropathy >= 1.6),
    a hydrophobic signal-peptide-like start, EAR repressor motifs, basic nuclear-signal-like stretches,
    an ER-retention end, and the S+T / D+E make-up of the first 50 residues (transit peptides are rich
    in S and T and poor in D and E)."""
    s = re.sub(r"[^A-Z]", "", seq.upper())
    n = len(s)
    if n == 0:
        return [np.nan] * len(PROTEIN_SIGNAL_COLUMNS)
    h = np.array([_KYTE_DOOLITTLE.get(c, 0.0) for c in s], dtype=np.float32)
    c = np.concatenate([[0.0], np.cumsum(h)])
    tm = 0
    if n >= 19:
        w = (c[19:] - c[:-19]) / 19 >= 1.6
        k = 0
        while k < len(w):                       # count separate hydrophobic stretches
            if w[k]:
                tm += 1
                k += 19
                while k < len(w) and w[k]:
                    k += 1
            else:
                k += 1
    start = h[:35]
    sp = 0.0
    if len(start) >= 10:
        cs = np.concatenate([[0.0], np.cumsum(start)])
        sp = float(((cs[10:] - cs[:-10]) / 10 >= 1.9)[:20].any())
    head = s[:50]
    ear = len(re.findall(r"(?=L[^L]L[^L]L)", s)) + len(re.findall(r"(?=DLN..P)", s))   # not inside poly-L stretches
    nls = len(re.findall(r"[KR]{4,}", s)) + len(re.findall(r"(?=[KR]{2}.{10,12}[KR]{3})", s))
    return [float(n), float(h.mean()), float(tm), sp, float(ear), float(nls),
            float(bool(re.search(r"[KH]DEL$", s))), (head.count("S") + head.count("T")) / len(head),
            (head.count("D") + head.count("E")) / len(head)]


def chromosome_neighbours(bed: pd.DataFrame, index: dict, window: int, max_n: int = 30):
    """For each gene: the genes on the same chromosome within +-window bp (centre to centre), up to the
    max_n nearest, weighted 1 / (1 + distance / 20 kb). Returns CSR (indptr, neighbour, weight) and
    per gene (relative position on the chromosome, genes in the window)."""
    n = len(index)
    rel_pos = np.full(n, np.nan, dtype=np.float32)
    density = np.full(n, np.nan, dtype=np.float32)
    rows, cols, vals = [], [], []
    b = bed.drop_duplicates("Gene_ID")
    b = b[b["Gene_ID"].isin(index)]
    for chrom, grp in b.groupby("Chrom", sort=False):
        mid = ((grp["Start0"].to_numpy() + grp["End"].to_numpy()) / 2).astype(np.float64)
        order = np.argsort(mid, kind="stable")
        mid = mid[order]
        gi = grp["Gene_ID"].to_numpy()[order]
        length = max(float(grp["End"].max()), 1.0)
        lo = np.searchsorted(mid, mid - window, side="left")
        hi = np.searchsorted(mid, mid + window, side="right")
        for k in range(len(mid)):
            g = index[gi[k]]
            rel_pos[g] = mid[k] / length
            idx = np.r_[lo[k]:k, k + 1:hi[k]]
            density[g] = len(idx)
            if len(idx) > max_n:
                idx = idx[np.argsort(np.abs(mid[idx] - mid[k]), kind="stable")[:max_n]]
            if len(idx):
                d = np.abs(mid[idx] - mid[k])
                rows.extend([g] * len(idx))
                cols.extend(index[x] for x in gi[idx])
                vals.extend(1.0 / (1.0 + d / 20000.0))
    rows, cols, vals = np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64), np.array(vals, dtype=np.float64)
    return _csr(n, rows, cols, vals), rel_pos, density


def neighbour_coexpression(P_rows, csr, k=10) -> np.ndarray:
    """Mean Pearson r between each gene's expression profile and those of its k nearest chromosome
    neighbours (genes in one chromatin neighbourhood are often expressed together). P_rows: genes x
    conditions with NaN rows for genes without expression data."""
    indptr, nbr, w = csr
    n = len(indptr) - 1
    Z = np.asarray(P_rows, dtype=np.float32)
    ok = ~np.isnan(Z).any(axis=1)
    Zc = np.where(ok[:, None], Z, 0.0)
    Zc = Zc - Zc.mean(axis=1, keepdims=True)
    sd = np.linalg.norm(Zc, axis=1)
    Zc = Zc / np.where(sd > 0, sd, 1.0)[:, None]
    ok &= sd > 0
    out = np.full(n, np.nan, dtype=np.float32)
    pairs_g, pairs_j = [], []
    for g in range(n):
        if not ok[g]:
            continue
        sl = slice(indptr[g], indptr[g + 1])
        cand = nbr[sl][np.argsort(-w[sl], kind="stable")][:k]
        cand = cand[ok[cand]]
        pairs_g.extend([g] * len(cand))
        pairs_j.extend(cand.tolist())
    pairs_g, pairs_j = np.array(pairs_g, dtype=np.int64), np.array(pairs_j, dtype=np.int64)
    sums, cnt = np.zeros(n), np.zeros(n)
    for s in range(0, len(pairs_g), 50000):
        a, b = pairs_g[s:s + 50000], pairs_j[s:s + 50000]
        r = np.einsum("ij,ij->i", Zc[a], Zc[b])
        np.add.at(sums, a, r)
        np.add.at(cnt, a, 1)
    has = cnt > 0
    out[has] = (sums[has] / cnt[has]).astype(np.float32)
    return out


def _csr_gba(csr, pos, known, n):
    """Guilt by association over a weighted neighbour list: summed weight of known examples, share
    known among studied neighbours, strongest link to a known example. A gene is never its own
    neighbour, so its own label never enters."""
    indptr, partner, w = csr
    row = np.repeat(np.arange(n), np.diff(indptr))
    pw = np.where(pos[partner], w, 0.0)
    s_pos = np.bincount(row, weights=pw, minlength=n)
    s_known = np.bincount(row, weights=np.where(known[partner], w, 0.0), minlength=n)
    best = np.zeros(n)
    np.maximum.at(best, row, pw)
    has = np.diff(indptr) > 0
    return np.column_stack([np.where(has, s_pos, np.nan),
                            np.where(s_known > 0, s_pos / np.where(s_known > 0, s_known, 1.0), np.nan),
                            np.where(has, best, np.nan)]).astype(np.float32)


# --------------------------------------------------------------------------------------------
# step 11: function (learn from the characterised genes, score the rest)
# --------------------------------------------------------------------------------------------
#
# For each category the model sees, per gene: data that describes the gene itself (expression
# pattern, promoter motifs, protein domains, OGR and ESM-2 embeddings) and "guilt by association"
# counts: how many of its co-expressed genes, STRING partners and domain-family members are known
# examples. Those counts use other genes' labels, so in every test the labels of the test genes
# are hidden first and the counts recomputed: the model never sees an answer it is graded on.

FN_SOURCES = [  # (data type, blocks describing the gene itself, guilt-by-association counts)
    ("co-expression", ["expression"], ["coexp"]),
    ("tissue co-expression", [], ["tissue_coexp"]),
    ("STRING links", ["ppi_degree"], ["ppi"]),
    ("protein domains", ["pfam"], ["family"]),
    ("promoter motifs", ["motifs"], []),
    ("known TF binding sites", [], ["tfreg"]),
    ("OGR DNA embedding", ["ogr"], []),
    ("protein embedding", ["esm"], []),
    ("GO slim + KEGG", ["go_slim", "kegg", "homolog"], []),
    ("gene/protein structure", ["structure", "protein_signals"], []),
    ("chromosome region", ["position"], ["chrom"]),
    ("BLAST relatives", [], ["relatives"]),
]
ALL_DATA = "all data"


class FunctionInputs:
    """Everything the function model can use, lined up on one gene list (the BED genes)."""

    def __init__(self, genes):
        self.genes = list(genes)
        self.n = len(self.genes)
        self.index = {g: i for i, g in enumerate(self.genes)}
        self.static = {}           # block -> (genes x features, feature names); NaN = no data
        self.coexp = None          # (neighbour index, correlation): genes x k, index -1 = none
        self.tissue_coexp = None   # [(tissue, neighbour index, correlation, module per gene; 0 = none)]
        self.ppi = None            # (indptr, partner, score): STRING partners of each gene
        self.family = None         # (indptr, token, token names): Pfam domains / families per gene
        self.family_members = None  # token -> gene indices
        self.tfreg = None          # (sites per gene x rice TF, TF gene index, TF family)
        self.chrom = None          # (indptr, neighbour, weight): genes nearby on the chromosome
        self.relatives = None      # (indptr, relative, identity / 100): BLAST relatives (blast step)
        self.condition = None      # (tissue names, means, treatment names, responses), for the evidence
        self.motif_names = []
        self.motif_counts = None   # genes x motif: sites in the whole promoter (for the evidence)
        self.motif_near = None     # the same, near the TSS only (None: promoter not split)
        self.tfreg_near = None     # like tfreg[0], near the TSS only
        self.promoter_parts = None  # labels of the near and far promoter parts, e.g. "within 1 kb of the TSS"

    def align(self, ids, X) -> np.ndarray:
        M = np.full((self.n, X.shape[1]), np.nan, dtype=np.float32)
        src = [i for i, g in enumerate(ids) if g in self.index]
        if src:
            M[[self.index[ids[i]] for i in src]] = X[src]
        return M

    def add_static(self, name, ids, X, columns):
        self.static[name] = (self.align(ids, X), list(columns))

    def sources(self):
        have = set(self.static) | {name for name, v in (("coexp", self.coexp), ("ppi", self.ppi),
                                                        ("tissue_coexp", self.tissue_coexp),
                                                        ("family", self.family), ("tfreg", self.tfreg),
                                                        ("chrom", self.chrom), ("relatives", self.relatives))
                                   if v is not None}
        return [(label, [b for b in st if b in have], [g for g in lf if g in have])
                for label, st, lf in FN_SOURCES if any(b in have for b in st + lf)]

    def coverage(self, blocks, groups) -> int:
        have = np.zeros(self.n, dtype=bool)
        for b in blocks:
            have |= ~np.isnan(self.static[b][0]).all(axis=1)
        if "coexp" in groups:
            have |= (self.coexp[0] >= 0).any(axis=1)
        if "tissue_coexp" in groups:
            for _, nb_t, _, _ in self.tissue_coexp:
                have |= (nb_t >= 0).any(axis=1)
        if "ppi" in groups:
            have |= np.diff(self.ppi[0]) > 0
        if "family" in groups:
            have |= np.diff(self.family[0]) > 0
        if "tfreg" in groups:
            have |= np.nan_to_num(self.tfreg[0]).sum(axis=1) > 0
        for name, csr in (("chrom", self.chrom), ("relatives", self.relatives)):
            if name in groups:
                have |= np.diff(csr[0]) > 0
        return int(have.sum())


def _csr(n, rows, cols, vals=None):
    order = np.lexsort((cols, rows))
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))]).astype(np.int64)
    return indptr, cols[order], (vals[order] if vals is not None else None)


def _pca(X, k, seed):
    """Main axes of variation of an embedding (genes x many numbers -> genes x k numbers)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    k = int(min(k, X.shape[1], max(1, X.shape[0] - 1)))
    Z = np.nan_to_num(StandardScaler().fit_transform(np.asarray(X, dtype=np.float32)))
    pca = PCA(n_components=k, random_state=seed, svd_solver="randomized" if min(Z.shape) > 3 * k else "full")
    return pca.fit_transform(Z).astype(np.float32), float(pca.explained_variance_ratio_.sum())


def expression_summary(P, conditions, seed):
    """Overall level, peak, specificity (tau: 0 = everywhere alike, 1 = in one condition only) and
    either every condition (up to 30) or the 20 main expression patterns."""
    lin = np.expm1(np.clip(P, 0, 30))
    peak = lin.max(axis=1)
    tau = np.where(peak > 0, (1 - lin / np.where(peak > 0, peak, 1)[:, None]).sum(axis=1)
                   / max(1, P.shape[1] - 1), np.nan)
    cols = ["expression: mean", "expression: max", "expression: specificity (tau)"]
    parts = [P.mean(axis=1, keepdims=True), P.max(axis=1, keepdims=True), tau[:, None]]
    if P.shape[1] <= 30:
        cols += [f"expression: {c}" for c in conditions]
        parts.append(P)
    else:
        pcs, _ = _pca(P, 20, seed)
        cols += [f"expression pattern {j + 1}" for j in range(pcs.shape[1])]
        parts.append(pcs)
    return cols, np.hstack(parts).astype(np.float32)


def gene_family_tokens(up: pd.DataFrame) -> dict:
    """Pfam domains and UniProt protein families ('Belongs to the ... family') per MSU locus. Both are
    assigned from the protein sequence, not from what papers say the gene does."""
    tokens = defaultdict(set)
    pfam = up["Pfam"] if "Pfam" in up.columns else pd.Series("", index=up.index)
    fams = up["Protein_families"] if "Protein_families" in up.columns else pd.Series("", index=up.index)
    for g, pf, fam in zip(up["MSU_ID"], pfam, fams):
        tokens[g].update(re.findall(r"PF\d{5}", str(pf)))
        for part in re.split(r"[;,]\s*", str(fam)):
            part = part.strip().rstrip(".")
            if part:
                tokens[g].add("family: " + part)
    return tokens


def load_function_inputs(args, genes) -> FunctionInputs:
    inp = FunctionInputs(genes)
    feat, out = Path(args.features_dir), Path(args.out_dir)
    cx = feat / "coexp.npz"
    expr_rows = None                  # expression profiles on the gene list (for chromosome neighbours)
    stage("function", "reading the expression and co-expression data")
    if cx.exists():
        with np.load(cx, allow_pickle=False) as z:
            ids = [str(x) for x in z["gene_ids"]]
            conditions = [str(x) for x in z["conditions"]]
            P, nbr, r = z["profiles"].astype(np.float32), z["neighbours"], z["correlation"].astype(np.float32)
            t_names = [str(x) for x in z["tissue_names"]] if "tissue_names" in z.files else []
            T = z["tissue_means"].astype(np.float32) if t_names else np.zeros((len(ids), 0), np.float32)
            r_names = [str(x) for x in z["treatment_names"]] if "treatment_names" in z.files else []
            R = z["treatment_responses"].astype(np.float32) if r_names else np.zeros((len(ids), 0), np.float32)
        cols, M = expression_summary(P, conditions, args.seed)
        cols += [f"tissue: {t}" for t in t_names] + [f"response to {t}" for t in r_names]
        inp.add_static("expression", ids, np.hstack([M, T, R]), cols)
        expr_rows = np.full((inp.n, P.shape[1]), np.nan, dtype=np.float32)
        here = [(i, inp.index[g]) for i, g in enumerate(ids) if g in inp.index]
        if here:
            expr_rows[[b for _, b in here]] = P[[a for a, _ in here]]
        if t_names or r_names:
            pos_ = [inp.index.get(g, -1) for g in ids]
            Tu = np.full((inp.n, T.shape[1]), np.nan, dtype=np.float32)
            Ru = np.full((inp.n, R.shape[1]), np.nan, dtype=np.float32)
            ok_ = [i for i, p in enumerate(pos_) if p >= 0]
            Tu[[pos_[i] for i in ok_]], Ru[[pos_[i] for i in ok_]] = T[ok_], R[ok_]
            inp.condition = (t_names, Tu, r_names, Ru)
        pos = np.array([inp.index.get(g, -1) for g in ids])
        nb = np.full((inp.n, nbr.shape[1]), -1, dtype=np.int64)
        rr = np.zeros((inp.n, nbr.shape[1]), dtype=np.float32)
        mapped = np.where(nbr >= 0, pos[np.clip(nbr, 0, None)], -1)
        ok = pos >= 0
        nb[pos[ok]], rr[pos[ok]] = mapped[ok], r[ok]
        inp.coexp = (nb, rr)
    ct = feat / "coexp_tissues.npz"
    stage("function", "reading the per-tissue co-expression")
    if ct.exists():                   # per-tissue networks and modules (coexp step)
        with np.load(ct, allow_pickle=False) as z:
            ids = [str(x) for x in z["gene_ids"]]
            pos = np.array([inp.index.get(g, -1) for g in ids])
            ok = pos >= 0
            nets = []
            for ti, t in enumerate(str(x) for x in z["tissues"]):
                nbr, r = z[f"neighbours_{ti}"], z[f"correlation_{ti}"].astype(np.float32)
                nb = np.full((inp.n, nbr.shape[1]), -1, dtype=np.int64)
                rr = np.zeros((inp.n, nbr.shape[1]), dtype=np.float32)
                mapped = np.where(nbr >= 0, pos[np.clip(nbr, 0, None)], -1)
                nb[pos[ok]], rr[pos[ok]] = mapped[ok], r[ok]
                mod = np.zeros(inp.n, dtype=np.int64)
                mod[pos[ok]] = z[f"module_{ti}"][ok]
                nets.append((t, nb, rr, mod))
        if nets:
            inp.tissue_coexp = nets
    edges_p = feat / "ppi_edges.tsv.gz"
    stage("function", "reading the STRING links")
    if edges_p.exists():
        e = pd.read_csv(edges_p, sep="\t", dtype={"gene_a": str, "gene_b": str})
        a, b = e["gene_a"].map(inp.index), e["gene_b"].map(inp.index)
        keep = (a.notna() & b.notna()).to_numpy()
        a, b = a[keep].astype(int).to_numpy(), b[keep].astype(int).to_numpy()
        w = e["score"].to_numpy(dtype=float)[keep]
        rows, cols, vals = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([w, w])
        inp.ppi = _csr(inp.n, rows, cols, vals)
        D = np.column_stack([np.bincount(rows, minlength=inp.n), np.bincount(rows, weights=vals, minlength=inp.n)])
        D = D.astype(np.float32)
        genes_file = feat / "ppi_genes.txt"
        if genes_file.exists():   # genes STRING does not cover: unknown, not "no partners"
            in_string = set(genes_file.read_text(encoding="utf-8").split())
            D[[i for i, g in enumerate(inp.genes) if g not in in_string]] = np.nan
        inp.static["ppi_degree"] = (D, ["STRING: partners", "STRING: summed link score"])
    stage("function", "reading the protein domains (UniProt)")
    up = _read_out(out / "uniprot_by_gene.csv")
    if up is not None and len(up):
        tokens = gene_family_tokens(up)
        size = Counter(t for g, ts in tokens.items() if g in inp.index for t in ts)
        names = sorted(t for t, n in size.items() if n >= 2)
        if names:
            tid = {t: i for i, t in enumerate(names)}
            pairs = [(inp.index[g], tid[t]) for g, ts in tokens.items() if g in inp.index for t in ts if t in tid]
            rows = np.array([p[0] for p in pairs], dtype=np.int64)
            toks = np.array([p[1] for p in pairs], dtype=np.int64)
            indptr, tok_sorted, _ = _csr(inp.n, rows, toks)
            inp.family = (indptr, tok_sorted, names)
            members = defaultdict(list)
            for g_i, t_i in zip(rows, toks):
                members[t_i].append(g_i)
            inp.family_members = {t: np.array(v) for t, v in members.items()}
            pf = [t for t in names if t.startswith("PF") and size[t] >= 10]
            pf = sorted(pf, key=lambda t: -size[t])[:300]
            if pf:
                col = {t: j for j, t in enumerate(pf)}
                B = np.zeros((inp.n, len(pf)), dtype=np.float32)
                with_domains = np.zeros(inp.n, dtype=bool)
                for g, ts in tokens.items():
                    if g in inp.index:
                        with_domains[inp.index[g]] = bool(ts)
                        for t in ts:
                            if t in col:
                                B[inp.index[g], col[t]] = 1.0
                B[~with_domains] = np.nan    # no UniProt domains: unknown rather than "none"
                inp.static["pfam"] = (B, [f"domain {t}" for t in pf])
    mh = feat / "motif_hits.npz"
    stage("function", "reading the promoter motifs")
    if mh.exists():
        with np.load(mh, allow_pickle=False) as z:
            ids = [str(x) for x in z["gene_ids"]]
            counts = z["counts"].astype(np.float32)
            strong = z["counts_strong"].astype(np.float32) if "counts_strong" in z.files else counts.copy()
            near = z["counts_near"].astype(np.float32) if "counts_near" in z.files else None
            strong_near = z["counts_strong_near"].astype(np.float32) if "counts_strong_near" in z.files else None
            bp = [int(x) for x in z["promoter_bp"]] if "promoter_bp" in z.files else None
            placed = z["placed"]
            mnames = [f"{i} {n}" for i, n in zip(z["motif_ids"], z["motif_names"])]
            source = ([str(s) for s in z["motif_source"]] if "motif_source" in z.files
                      else [JASPAR_SOURCE] * len(mnames))
            tf_genes = [str(s) for s in z["motif_tf_genes"]] if "motif_tf_genes" in z.files else [""] * len(mnames)
            family = (dict(zip((str(g) for g in z["tf_family_genes"]), (str(f) for f in z["tf_family_names"])))
                      if "tf_family_genes" in z.files else {})
        # sites near the TSS apart from the farther ones: most working sites sit close to the start,
        # and far-away chance matches would otherwise drown them
        split = near is not None and strong_near is not None and bp is not None and bp[0] > bp[1]
        for c_ in (counts, strong) + ((near, strong_near) if split else ()):
            c_[~placed] = np.nan
        share = (counts[placed] > 0).mean(axis=0)
        jaspar = np.array([s == JASPAR_SOURCE for s in source])
        # the rice TF matrices are mostly JASPAR's Arabidopsis motifs again, so the motif block uses
        # JASPAR when it is there; the rice ones are used through the TFs they belong to (below)
        keep = (share >= 0.005) & (jaspar if jaspar.any() else True)
        kept = [n for n, k in zip(mnames, keep) if k]
        inp.motif_names = kept
        inp.motif_counts = inp.align(ids, counts[:, keep])
        if split:
            inp.promoter_parts = (f"within {bp[1] / 1000:g} kb of the TSS",
                                  f"{bp[1] / 1000:g}-{bp[0] / 1000:g} kb upstream")
            inp.motif_near = inp.align(ids, near[:, keep])
            inp.add_static("motifs", ids, np.hstack([near[:, keep], counts[:, keep] - near[:, keep]]),
                           [f"motif {n} ({inp.promoter_parts[0]})" for n in kept]
                           + [f"motif {n} ({inp.promoter_parts[1]})" for n in kept])
        else:
            inp.add_static("motifs", ids, counts[:, keep], [f"motif {n}" for n in kept])
        pairs = [(m, inp.index[g]) for m, gs in enumerate(tf_genes) for g in gs.split(";") if g in inp.index]
        if pairs:   # strong binding sites (10x stricter cut-off: fewer chance hits) per rice TF gene
            tfs = sorted({t for _, t in pairs})
            mcols = sorted({m for m, _ in pairs})
            col_t, col_m = {t: j for j, t in enumerate(tfs)}, {m: j for j, m in enumerate(mcols)}
            P = np.zeros((len(mcols), len(tfs)), dtype=np.float32)
            for m, t in pairs:
                P[col_m[m], col_t[t]] = 1.0
            src = [i for i, g in enumerate(ids) if g in inp.index]

            def per_tf(counts_):
                C = np.full((inp.n, len(mcols)), np.nan, dtype=np.float32)
                C[[inp.index[ids[i]] for i in src]] = counts_[np.ix_(src, mcols)]
                S_ = np.nan_to_num(C) @ P
                S_[np.isnan(C).all(axis=1)] = np.nan
                return S_.astype(np.float32)

            inp.tfreg = (per_tf(strong), np.array(tfs, dtype=np.int64), [family.get(inp.genes[t], "") for t in tfs])
            if split:
                inp.tfreg_near = per_tf(strong_near)
            log("function", f"rice TF motifs: {len(tfs)} TF genes with known binding motifs")
    for name, d, label in (("ogr", args.emb_dir, "OGR"), ("esm", Path(args.features_dir) / "esm", "ESM-2")):
        stage("function", f"reading the {label} embeddings")
        cache = load_vector_cache(d)
        if cache is not None:
            ids, X = cache
            pcs, var = _pca(X, args.embedding_dims, args.seed)
            inp.add_static(name, ids, pcs, [f"{label} axis {j + 1}" for j in range(pcs.shape[1])])
            log("function", f"{label} embeddings: {len(ids):,} genes, {X.shape[1]} numbers each, summarised by "
                            f"{pcs.shape[1]} main axes ({var:.0%} of the variation)")
    stage("function", "reading GO slim, KEGG, gene structure, protein signals, chromosome region, BLAST relatives")
    load_more_inputs(args, inp, expr_rows)
    return inp


def load_more_inputs(args, inp: FunctionInputs, expr_rows) -> None:
    """GO slim, KEGG, Arabidopsis homologs, gene structure, protein signals, chromosome region and
    BLAST relatives (each only when its file is there)."""
    out, feat = Path(args.out_dir), Path(args.features_dir)
    if args.go_slim and Path(args.go_slim).exists():
        terms, _, homologs = load_go_slim(args.go_slim)
        size = Counter(t for g, ts in terms.items() if g in inp.index for t in ts)
        keep = sorted(t for t, k in size.items() if k >= 10)
        if keep:
            col = {t: j for j, t in enumerate(keep)}
            B = np.full((inp.n, len(keep)), np.nan, dtype=np.float32)
            for g, ts in terms.items():
                if g in inp.index:
                    B[inp.index[g]] = 0.0
                    for t in ts:
                        if t in col:
                            B[inp.index[g], col[t]] = 1.0
            inp.static["go_slim"] = (B, [f"GO slim {t}" for t in keep])
        H = np.array([[1.0 if homologs.get(g) else 0.0] for g in inp.genes], dtype=np.float32)
        inp.static["homolog"] = (H, ["has an Arabidopsis homolog (MSU GO slim)"])
        log("function", f"MSU GO slim: {len(keep)} terms on {sum(1 for g in terms if g in inp.index):,} genes; "
                        f"{int(H.sum()):,} genes with an Arabidopsis homolog")
    kegg = _read_out(out / "kegg_pathways_by_gene.csv")
    if kegg is not None and len(kegg):
        kegg = kegg[~kegg["Pathway_ID"].map(lambda q: bool(_GLOBAL_KEGG.match(q))) & kegg["MSU_ID"].isin(inp.index)]
        size = kegg["Pathway_ID"].value_counts()
        keep = sorted(size[size >= 10].index)
        if keep:
            col = {q: j for j, q in enumerate(keep)}
            B = np.zeros((inp.n, len(keep)), dtype=np.float32)
            for g, q in zip(kegg["MSU_ID"], kegg["Pathway_ID"]):
                if q in col:
                    B[inp.index[g], col[q]] = 1.0
            names = dict(zip(kegg["Pathway_ID"], kegg["Pathway_name"]))
            inp.static["kegg"] = (B, [f"KEGG {q} {names.get(q, '')}".strip() for q in keep])
    if args.gff and Path(args.gff).exists():
        cache = feat / "gene_structure.tsv"
        stamp = f"{Path(args.gff).resolve()}|{Path(args.gff).stat().st_size}|{int(Path(args.gff).stat().st_mtime)}"
        meta_p = cache.with_suffix(".json")
        if cache.exists() and meta_p.exists() and json.loads(meta_p.read_text()).get("gff") == stamp:
            gs = pd.read_csv(cache, sep="\t", dtype={"Gene": str})
        else:
            gs = gene_structure(args.gff)
            feat.mkdir(parents=True, exist_ok=True)
            gs.to_csv(cache, sep="\t", index=False)
            meta_p.write_text(json.dumps({"gff": stamp}), encoding="utf-8")
        if len(gs):
            cols = ["Transcripts", "Exons", "CDS_length", "Gene_span", "Mean_intron", "UTR5", "UTR3"]
            inp.add_static("structure", gs["Gene"].tolist(), gs[cols].to_numpy(dtype=np.float32),
                           ["gene: transcripts", "gene: exons", "gene: CDS length", "gene: span", "gene: mean intron",
                            "gene: 5' UTR", "gene: 3' UTR"])
    if args.proteins and Path(args.proteins).exists():
        prot = read_proteins(args.proteins)
        ids = [g for g in prot if g in inp.index]
        if ids:
            inp.add_static("protein_signals", ids, np.array([protein_signals(prot[g]) for g in ids], dtype=np.float32),
                           PROTEIN_SIGNAL_COLUMNS)
    rel_p = feat / "blast" / "protein_relatives.tsv.gz"
    if rel_p.exists():
        rel = pd.read_csv(rel_p, sep="\t", dtype={"gene_a": str, "gene_b": str})
        a, b = rel["gene_a"].map(inp.index), rel["gene_b"].map(inp.index)
        ok = (a.notna() & b.notna()).to_numpy()
        if ok.any():
            a, b = a[ok].astype(int).to_numpy(), b[ok].astype(int).to_numpy()
            w = rel["identity"].to_numpy(dtype=float)[ok] / 100.0
            pair = {}
            for x, y_, v in zip(np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([w, w])):
                if x != y_ and v > pair.get((x, y_), 0.0):
                    pair[(x, y_)] = v
            keys = np.array(list(pair), dtype=np.int64).reshape(-1, 2)
            inp.relatives = _csr(inp.n, keys[:, 0], keys[:, 1], np.array(list(pair.values()), dtype=np.float64))
            log("function", f"BLAST relatives: {int((np.diff(inp.relatives[0]) > 0).sum()):,} genes with a relative "
                            f"(>= {RELATIVE_IDENTITY:g}% identity)")
    if args.bed and Path(args.bed).exists():
        csr, rel_pos, density = chromosome_neighbours(read_bed(args.bed), inp.index, args.chrom_window)
        inp.chrom = csr
        cols = ["chromosome: relative position", f"chromosome: genes within {args.chrom_window // 1000} kb"]
        parts = [rel_pos, density]
        if expr_rows is not None:
            cols.append("chromosome: co-expression with nearest genes")
            parts.append(neighbour_coexpression(expr_rows, csr))
        if inp.relatives is not None:
            indptr, nbr, _ = csr
            r_ind, r_nbr, _ = inp.relatives
            tandem = np.zeros(inp.n, dtype=np.float32)
            for g in range(inp.n):
                near = set(nbr[indptr[g]:indptr[g + 1]].tolist())
                if near:
                    tandem[g] = len(near.intersection(r_nbr[r_ind[g]:r_ind[g + 1]].tolist()))
            cols.append("chromosome: BLAST relatives nearby (tandem copies)")
            parts.append(tandem)
        inp.static["position"] = (np.column_stack(parts).astype(np.float32), cols)


def label_features(inp: FunctionInputs, y: np.ndarray) -> dict:
    """Guilt-by-association counts for one category from the labels in y (1 = known example,
    0 = studied for something else, NaN = unknown or hidden for testing). A gene's own label never
    enters its own counts."""
    out = {}
    known = ~np.isnan(y)
    pos = y == 1
    if inp.coexp is not None:
        nb, r = inp.coexp
        valid = nb >= 0
        j = np.clip(nb, 0, None)
        p_nb, k_nb = valid & pos[j], valid & known[j]
        npos, nknown = p_nb.sum(axis=1), k_nb.sum(axis=1)
        has = valid.any(axis=1)
        out["coexp"] = (np.column_stack([
            np.where(has, npos / nb.shape[1], np.nan),
            np.where(nknown > 0, npos / np.maximum(nknown, 1), np.nan),
            np.where(has, np.where(p_nb, r, 0.0).sum(axis=1), np.nan)]).astype(np.float32),
            ["co-expressed genes: share known", "co-expressed studied genes: share known",
             "co-expressed genes: summed r of known"])
    if inp.tissue_coexp is not None:
        cols, names = [], []
        for t, nb, r, mod in inp.tissue_coexp:
            valid = nb >= 0
            j = np.clip(nb, 0, None)
            p_nb, k_nb = valid & pos[j], valid & known[j]
            npos, nknown = p_nb.sum(axis=1), k_nb.sum(axis=1)
            has = valid.any(axis=1)
            m_pos = np.bincount(mod, weights=pos.astype(float), minlength=int(mod.max()) + 1)
            m_known = np.bincount(mod, weights=known.astype(float), minlength=int(mod.max()) + 1)
            in_mod = mod > 0
            p_m = m_pos[mod] - pos                      # the gene's own label left out
            k_m = m_known[mod] - known
            cols += [np.where(has, npos / nb.shape[1], np.nan),
                     np.where(nknown > 0, npos / np.maximum(nknown, 1), np.nan),
                     np.where(has, np.where(p_nb, r, 0.0).sum(axis=1), np.nan),
                     np.where(in_mod & (k_m > 0), p_m / np.maximum(k_m, 1), np.nan),
                     np.where(in_mod, p_m, np.nan)]
            names += [f"{t} co-expressed genes: share known", f"{t} co-expressed studied genes: share known",
                      f"{t} co-expressed genes: summed r of known", f"{t} module: share of studied members known",
                      f"{t} module: known members"]
        out["tissue_coexp"] = (np.column_stack(cols).astype(np.float32), names)
    if inp.ppi is not None:
        indptr, partner, w = inp.ppi
        row = np.repeat(np.arange(inp.n), np.diff(indptr))
        pw = np.where(pos[partner], w, 0.0)
        s_pos = np.bincount(row, weights=pw, minlength=inp.n)
        s_known = np.bincount(row, weights=np.where(known[partner], w, 0.0), minlength=inp.n)
        best = np.zeros(inp.n)
        np.maximum.at(best, row, pw)
        has = np.diff(indptr) > 0
        out["ppi"] = (np.column_stack([
            np.where(has, s_pos, np.nan),
            np.where(s_known > 0, s_pos / np.where(s_known > 0, s_known, 1.0), np.nan),
            np.where(has, best, np.nan)]).astype(np.float32),
            ["STRING partners: summed score of known", "STRING studied partners: share known",
             "STRING: best link to a known gene"])
    if inp.family is not None:
        indptr, tok, names = inp.family
        row = np.repeat(np.arange(inp.n), np.diff(indptr))
        p_t = np.bincount(tok, weights=pos[row].astype(float), minlength=len(names))
        k_t = np.bincount(tok, weights=known[row].astype(float), minlength=len(names))
        p = p_t[tok] - pos[row]            # family members other than the gene itself
        k = k_t[tok] - known[row]
        prior = (pos.sum() - pos[row]) / np.maximum(1, known.sum() - known[row])
        rate = (p + 2 * prior) / (k + 2)   # share known, pulled towards the average for small families
        best_rate, best_pos = np.full(inp.n, np.nan), np.full(inp.n, np.nan)
        np.fmax.at(best_rate, row, rate)
        np.fmax.at(best_pos, row, p)
        out["family"] = (np.column_stack([best_rate, best_pos]).astype(np.float32),
                         ["domain family: share of studied members known", "domain family: known members"])
    if inp.tfreg is not None:
        S_all, tf, _ = inp.tfreg
        k_t, s_t = pos[tf].astype(np.float32), known[tf].astype(np.float32)
        has = ~np.isnan(S_all).all(axis=1)
        parts = ([(S_all, "")] if inp.tfreg_near is None else
                 [(inp.tfreg_near, f" ({inp.promoter_parts[0]})"), (S_all - inp.tfreg_near, f" ({inp.promoter_parts[1]})")])
        cols, names = [], []
        for S, where in parts:
            S0 = np.nan_to_num(S)
            sites = S0 @ k_t                                 # sites of TFs known for this category
            studied = S0 @ s_t                               # sites of TFs studied at all
            n_tfs = (S0 > 0).astype(np.float32) @ k_t
            own = S0[tf, np.arange(len(tf))]                 # a TF's sites in its own promoter: leave its
            sites[tf] -= own * k_t                           # own label out of its own counts
            studied[tf] -= own * s_t
            n_tfs[tf] -= (own > 0) * k_t
            cols += [np.where(has, sites, np.nan), np.where(has, n_tfs, np.nan),
                     np.where(has & (studied > 0), sites / np.where(studied > 0, studied, 1.0), np.nan)]
            names += [f"known TFs: binding sites in promoter{where}", f"known TFs: how many bind{where}",
                      f"known TFs: share of studied TFs' sites{where}"]
        out["tfreg"] = (np.column_stack(cols).astype(np.float32), names)
    if inp.chrom is not None:
        out["chrom"] = (_csr_gba(inp.chrom, pos, known, inp.n),
                        ["nearby genes: weighted known", "nearby studied genes: share known",
                         "nearby: closest known (weight)"])
    if inp.relatives is not None:
        out["relatives"] = (_csr_gba(inp.relatives, pos, known, inp.n),
                            ["BLAST relatives: summed identity of known", "BLAST studied relatives: share known",
                             "BLAST: highest identity to a known gene"])
    return out


def _design(inp, lf, blocks, groups, rows=None):
    sel = slice(None) if rows is None else rows
    mats = [inp.static[b][0][sel] for b in blocks] + [lf[g][0][sel] for g in groups]
    return np.hstack(mats) if mats else np.zeros((inp.n if rows is None else len(rows), 0), dtype=np.float32)


def _fit_classifier(X, y, args):
    """Gradient-boosted trees: copes with missing data, mixed scales and non-linear effects. Known
    examples and counter-examples weigh the same in total, however unbalanced they are."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    y = np.asarray(y).astype(int)
    n_pos, n_neg = max(1, int(y.sum())), max(1, int(len(y) - y.sum()))
    weight = np.where(y == 1, len(y) / (2 * n_pos), len(y) / (2 * n_neg))
    model = HistGradientBoostingClassifier(learning_rate=args.fn_learning_rate, max_iter=args.fn_trees,
                                           max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=1.0,
                                           early_stopping=False, random_state=args.seed)
    X = np.asarray(X)
    empty = np.isnan(X).all(axis=0)
    if empty.any():   # a data type with no value on any training gene: newer scikit-learn stops on such a
        X = X.copy()  # column, so it gets one constant value (a tree never splits on it either way)
        X[:, empty] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, sample_weight=weight)
    return model


def _rank_metrics(y, s):
    """How well the scores put the known examples first. AUROC: 0.5 = random, 1 = perfect.
    AUPRC: average precision, compared with the share of known examples (what random gets)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return None
    ranked = y[np.argsort(-s, kind="stable")]
    base = n_pos / len(y)
    ap = float(average_precision_score(y, s))
    return {"Genes_tested": len(y), "Known_genes_tested": n_pos, "Share_known": round(base, 4),
            "AUROC": round(float(roc_auc_score(y, s)), 4), "AUPRC": round(ap, 4),
            "AUPRC_vs_random": round(ap / base, 2), "Precision_top10": round(float(ranked[:10].mean()), 3),
            "Precision_top_n": round(float(ranked[:n_pos].mean()), 3)}


def _precision_curve(y, s):
    order = np.argsort(-s, kind="stable")
    ys = np.asarray(y)[order]
    return np.asarray(s)[order], np.cumsum(ys) / np.arange(1, len(ys) + 1)


def _est_precision(scores, curve, min_n=10):
    """For each score: the share of known examples among the cross-validated genes that scored at
    least as high (at least the top min_n, so a single lucky gene does not decide it)."""
    s_sorted, prec = curve
    k = np.searchsorted(-s_sorted, -np.asarray(scores), side="right")
    k = np.clip(np.maximum(k, min(min_n, len(prec))), 1, len(prec))
    return prec[k - 1]


def _time_split(y, first_any, first_pos, cutoff):
    """Labels as they stood at the end of `cutoff`: training genes were characterised by then (a known
    example if a matching paper is that old); test genes were first characterised later."""
    known = ~np.isnan(y)
    undated = (y == 1) & np.isnan(first_pos)
    train = known & (first_any <= cutoff) & ~undated
    test = known & (first_any > cutoff) & ~undated
    y_then = np.full(len(y), np.nan)
    y_then[train] = (first_pos[train] <= cutoff).astype(float)
    return y_then, train, test


def _motif_enrichment(counts, y, known_idx) -> dict:
    """Odds ratio of having a site, known examples vs other studied genes, for the motifs clearly
    more common in the known examples (used only to explain predictions)."""
    has = counts[known_idx] > 0
    pos = y[known_idx] == 1
    a = has[pos].sum(axis=0)
    b = pos.sum() - a
    c = has[~pos].sum(axis=0)
    d = (~pos).sum() - c
    odds = ((a + 0.5) / (b + 0.5)) / ((c + 0.5) / (d + 0.5))
    keep = (a >= max(5, 0.1 * pos.sum())) & (odds >= 1.5)
    return {int(m): float(odds[m]) for m in np.flatnonzero(keep)}


def _evidence(inp, g, y, category, enrich, symbol) -> str:
    """Plain-language reasons behind one gene's score for one category."""
    parts = []
    if inp.coexp is not None:
        nb, r = inp.coexp
        hits = sorted(((float(r[g, k]), int(j)) for k, j in enumerate(nb[g]) if j >= 0 and y[j] == 1), reverse=True)
        if len(hits) >= 2:
            parts.append(f"co-expressed with {len(hits)} known genes among its {int((nb[g] >= 0).sum())} closest: "
                         + ", ".join(f"{symbol(j)} r={v:.2f}" for v, j in hits[:3]))
    if inp.tissue_coexp is not None:
        best = None
        for t, nb, r, mod in inp.tissue_coexp:
            hits = sorted(((float(r[g, k]), int(j)) for k, j in enumerate(nb[g]) if j >= 0 and y[j] == 1), reverse=True)
            if len(hits) >= 2 and (best is None or len(hits) > len(best[1])):
                best = (t, hits, int((nb[g] >= 0).sum()))
        if best:
            parts.append(f"in {best[0]} co-expressed with {len(best[1])} known genes among its {best[2]} closest: "
                         + ", ".join(f"{symbol(j)} r={v:.2f}" for v, j in best[1][:3]))
        for t, nb, r, mod in inp.tissue_coexp:
            if mod[g] > 0:
                members = np.flatnonzero(mod == mod[g])
                others = members[members != g]
                k_, p_ = int((~np.isnan(y[others])).sum()), int((y[others] == 1).sum())
                if p_ >= 2:
                    parts.append(f"{t} module {t}-M{int(mod[g])}: {p_} of its {k_} studied members are known")
    if inp.ppi is not None:
        indptr, partner, w = inp.ppi
        sl = slice(indptr[g], indptr[g + 1])
        hits = sorted(((float(v), int(j)) for j, v in zip(partner[sl], w[sl]) if y[j] == 1), reverse=True)
        if hits:
            parts.append(f"STRING links to {len(hits)} known gene{'s' if len(hits) > 1 else ''}: "
                         + ", ".join(f"{symbol(j)} {v:.2f}" for v, j in hits[:3]))
    if inp.family is not None:
        indptr, tok, names = inp.family
        best = None
        for t in tok[indptr[g]:indptr[g + 1]]:
            members = inp.family_members[int(t)]
            others = members[members != g]
            k = int((~np.isnan(y[others])).sum())
            p = int((y[others] == 1).sum())
            if p >= 2 and (best is None or (p + 1) / (k + 2) > best[0]):
                best = ((p + 1) / (k + 2), names[int(t)], p, k)
        if best:
            parts.append(f"{best[1]}: {best[2]} of the {best[3]} studied genes that share it are known")
    if enrich and inp.motif_counts is not None:
        M, Mn = inp.motif_counts, inp.motif_near
        found = sorted(((odds, m) for m, odds in enrich.items() if M[g, m] > 0), reverse=True)
        if found:
            parts.append("promoter motifs typical of known genes: " + ", ".join(
                f"{inp.motif_names[m].split(' ', 1)[-1]} x{int(M[g, m])} ("
                + (f"{int(Mn[g, m])} {inp.promoter_parts[0]}; " if Mn is not None else "") + f"{odds:.1f}x)"
                for odds, m in found[:3]))
    if inp.tfreg is not None:
        S, tf, fams = inp.tfreg
        found = sorted(((float(S[g, j]), int(t), fams[j]) for j, t in enumerate(tf)
                        if t != g and y[t] == 1 and S[g, j] > 0), reverse=True)
        if found:
            parts.append(f"binding sites of {len(found)} known TF{'s' if len(found) > 1 else ''} in its promoter: "
                         + ", ".join(f"{symbol(t)}{f' ({fam})' if fam else ''} x{int(n)}" for n, t, fam in found[:3]))
    if inp.relatives is not None:
        indptr, rel, w = inp.relatives
        sl = slice(indptr[g], indptr[g + 1])
        hits = sorted(((float(v), int(j)) for j, v in zip(rel[sl], w[sl]) if y[j] == 1), reverse=True)
        if hits:
            parts.append("BLAST relatives known: " + ", ".join(f"{symbol(j)} {v:.0%}" for v, j in hits[:3]))
    if inp.chrom is not None:
        indptr, nbr, w = inp.chrom
        sl = slice(indptr[g], indptr[g + 1])
        hits = sorted(((float(v), int(j)) for j, v in zip(nbr[sl], w[sl]) if y[j] == 1), reverse=True)
        if len(hits) >= 2:
            parts.append(f"{len(hits)} known genes nearby on the chromosome: "
                         + ", ".join(f"{symbol(j)} ({(1 / v - 1) * 20:.0f} kb)" for v, j in hits[:3]))
    if inp.condition is not None:
        tissues, T, treatments, R = inp.condition
        bits = []
        if len(tissues) and not np.isnan(T[g]).all():
            bits.append(f"highest in {tissues[int(np.nanargmax(T[g]))]}")
        if len(treatments) and not np.isnan(R[g]).all():
            up = [(float(R[g, j]), treatments[j]) for j in np.argsort(-np.nan_to_num(R[g], nan=-np.inf))[:2]
                  if R[g, j] >= 1.0]
            if up:
                bits.append("up under " + ", ".join(f"{name} (+{v:.1f})" for v, name in up))
        if bits:
            parts.append("expression: " + "; ".join(bits))
    return "; ".join(parts) if parts else ("no single strong clue; the score adds up many weak ones "
                                           "(expression pattern, sequence embeddings)")


def _function_setup(args, step="function"):
    """The function step's inputs, for rice_final.py and rice_omics_check.py (same checks as run_function).
    Returns (out_dir, labels, categories, modelled, inputs, sources)."""
    out = Path(args.out_dir)
    labels, cats = _read_out(out / "function_labels.csv"), _read_out(out / "function_categories.csv")
    if labels is None or cats is None:
        raise MissingDependency("no function labels yet; run the labels step first")
    require_files(step, [("gene BED file (run the bed step)", args.bed)])
    genes = read_bed(args.bed).drop_duplicates("Gene_ID")["Gene_ID"].tolist()
    modelled = [c for c, m in zip(cats["Category"], cats["Modelled"]) if m == "yes" and c in labels.columns]
    if getattr(args, "function_categories", None):
        wanted = [c.strip() for c in args.function_categories.split(",") if c.strip()]
        modelled = [c for c in modelled if c in wanted]
    inp = load_function_inputs(args, genes)
    sources = inp.sources()
    if not sources:
        raise MissingDependency("no data for the function model yet; run the motifs, ppi, coexp, embed or "
                                "protein-embed steps (or integrate with UniProt for protein domains)")
    return out, labels, cats, modelled, inp, sources


def run_function(args) -> None:
    try:
        from sklearn.model_selection import StratifiedKFold
    except ImportError as exc:
        raise MissingDependency("the function step needs scikit-learn (pip install scikit-learn)") from exc
    out = Path(args.out_dir)
    labels, cats = _read_out(out / "function_labels.csv"), _read_out(out / "function_categories.csv")
    if labels is None or cats is None:
        raise MissingDependency("no function labels yet; run the labels step first")
    require_files("function", [("gene BED file (run the bed step)", args.bed)])
    genes = read_bed(args.bed).drop_duplicates("Gene_ID")["Gene_ID"].tolist()
    modelled = [c for c, m in zip(cats["Category"], cats["Modelled"]) if m == "yes" and c in labels.columns]
    if args.function_categories:
        wanted = [c.strip() for c in args.function_categories.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in set(cats["Category"])]
        if unknown:
            raise PipelineError(f"--function-categories: no category named {unknown}; "
                                f"see {out / 'function_categories.csv'}")
        modelled = [c for c in modelled if c in wanted]
    if not modelled:
        raise MissingDependency(f"no function category has at least {args.min_positives} known genes "
                                f"(see {out / 'function_categories.csv'}; --min-positives sets the limit)")
    inp = load_function_inputs(args, genes)
    sources = inp.sources()
    if not sources:
        raise MissingDependency("no data for the function model yet; run the motifs, ppi, coexp, embed or "
                                "protein-embed steps (or integrate with UniProt for protein domains)")
    variants = {ALL_DATA: ([b for _, st, _ in sources for b in st], [g for _, _, lf in sources for g in lf])}
    if not args.no_ablation and len(sources) > 1:
        variants.update({f"{label} only": (st, lf) for label, st, lf in sources})
    for label, st, lf in sources:
        log("function", f"data: {label:20s} {inp.coverage(st, lf):>7,} of {inp.n:,} genes")
    missing = [label for label, _, _ in FN_SOURCES if label not in {s[0] for s in sources}]
    if missing:
        log("function", "not available (run their steps to add them): " + ", ".join(missing))

    lab = labels[labels["MSU_ID"].isin(inp.index)].reset_index(drop=True)
    li = lab["MSU_ID"].map(inp.index).to_numpy(dtype=int)
    first_any = np.full(inp.n, np.nan)
    first_any[li] = pd.to_numeric(lab["First_paper_year"], errors="coerce").to_numpy()
    first_pos = {}
    years = _read_out(out / "function_label_years.csv")
    if years is not None:
        for c, grp in years[years["Category"] != ANY_KEYWORD].groupby("Category"):
            arr = np.full(inp.n, np.nan)
            idx = grp["MSU_ID"].map(inp.index)
            ok = idx.notna().to_numpy()
            arr[idx[ok].astype(int).to_numpy()] = pd.to_numeric(grp["First_year"][ok], errors="coerce").to_numpy()
            first_pos[c] = arr
    dated = first_any[~np.isnan(first_any)]
    if str(args.time_cutoff).lower() == "auto":
        cutoff = int(np.floor(np.percentile(dated, 70))) if len(dated) >= 50 else None
    elif str(args.time_cutoff).lower() in ("none", "off", "no"):
        cutoff = None
    else:
        cutoff = int(args.time_cutoff)
    te = te_loci(args.locus_info)
    is_te = np.array([g in te for g in inp.genes])
    symbols = {}
    funrice = _read_out(out / "funricegenes_by_gene.csv")
    if funrice is not None:
        symbols = {g: s.split(";")[0].strip() for g, s in zip(funrice["MSU_ID"], funrice["Gene_symbols"]) if s}

    def symbol(i):
        return symbols.get(inp.genes[i]) or inp.genes[i]

    annotation = {}
    if Path(args.locus_info).exists():
        loci = load_locus_info(args.locus_info)
        annotation = dict(zip(loci["MSU_ID"], loci["Annotation"]))

    fits_per_cat = args.cv_folds * len(variants) + (len(variants) if cutoff is not None else 0) + 1
    log("function", f"{len(modelled)} categories x {len(variants)} model(s) ({', '.join(variants)}); "
                    f"{args.cv_folds}-fold cross-validation"
                    + (f" and a time split at {cutoff} (train on papers up to {cutoff}, test on genes first "
                       f"published later)" if cutoff is not None else "")
                    + f": {len(modelled) * fits_per_cat:,} models to fit")
    validation, scores, curves, candidates, labels_of, enrich_of = [], {}, {}, [], {}, {}
    started, fitted = time.time(), 0
    prog = Progress("function", len(modelled) * fits_per_cat, "models fitted")
    for ci, c in enumerate(modelled):
        y = np.full(inp.n, np.nan)
        y[li] = lab[c].astype(float).to_numpy()
        known_idx = np.flatnonzero(~np.isnan(y))
        n_pos = int(np.nansum(y))
        folds = min(args.cv_folds, n_pos, len(known_idx) - n_pos)
        if folds < 2:
            log("function", f"{c}: too few genes on one side to test; skipped")
            continue
        oof = {v: np.full(inp.n, np.nan) for v in variants}
        novel = np.zeros(inp.n, dtype=bool)
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.seed)
        for tr, te_ in skf.split(known_idx, y[known_idx]):
            tr_i, te_i = known_idx[tr], known_idx[te_]
            y_vis = y.copy()
            y_vis[te_i] = np.nan                    # hide the test genes' labels
            lf = label_features(inp, y_vis)
            if "family" in lf or "relatives" in lf:  # no studied relative with this function
                novel[te_i] = True
                if "family" in lf:
                    novel[te_i] &= ~(lf["family"][0][te_i, 1] > 0)
                if "relatives" in lf:
                    novel[te_i] &= ~(lf["relatives"][0][te_i, 2] > 0)
            for v, (st, gr) in variants.items():
                model = _fit_classifier(_design(inp, lf, st, gr, tr_i), y[tr_i], args)
                oof[v][te_i] = model.predict_proba(_design(inp, lf, st, gr, te_i))[:, 1]
                fitted += 1
                prog.update(done=fitted, note=f"category {ci + 1}/{len(modelled)}: {c}")
        test_name = f"{folds}-fold cross-validation"
        for v in variants:
            m = _rank_metrics(y[known_idx], oof[v][known_idx])
            if m:
                validation.append({"Category": c, "Test": test_name, "Model": v, **m})
        if inp.family is not None or inp.relatives is not None:
            sel = known_idx[novel[known_idx]]
            for v in variants:
                m = _rank_metrics(y[sel], oof[v][sel])
                if m and m["Known_genes_tested"] >= 5:
                    validation.append({"Category": c, "Test": "cross-validation, genes without a known relative",
                                       "Model": v, **m})
        if cutoff is not None and c in first_pos:
            y_then, train, test = _time_split(y, first_any, first_pos[c], cutoff)
            if (y_then[train] == 1).sum() >= 10 and (y[test] == 1).sum() >= 5 and (y[test] == 0).sum() >= 5:
                lf = label_features(inp, y_then)
                tr_i, te_i = np.flatnonzero(train), np.flatnonzero(test)
                for v, (st, gr) in variants.items():
                    model = _fit_classifier(_design(inp, lf, st, gr, tr_i), y_then[tr_i], args)
                    s = model.predict_proba(_design(inp, lf, st, gr, te_i))[:, 1]
                    m = _rank_metrics(y[te_i], s)
                    if m:
                        validation.append({"Category": c, "Test": f"papers up to {cutoff} -> genes first published "
                                                                   f"after {cutoff}", "Model": v, **m})
            fitted += len(variants)
        lf = label_features(inp, y)                 # final model: every label
        st, gr = variants[ALL_DATA]
        model = _fit_classifier(_design(inp, lf, st, gr, known_idx), y[known_idx], args)
        s = model.predict_proba(_design(inp, lf, st, gr))[:, 1]
        s[known_idx] = oof[ALL_DATA][known_idx]     # studied genes: their cross-validated score
        fitted += 1
        scores[c] = s
        curves[c] = _precision_curve(y[known_idx], oof[ALL_DATA][known_idx])
        enrich = _motif_enrichment(inp.motif_counts, y, known_idx) if inp.motif_counts is not None else {}
        labels_of[c], enrich_of[c] = y, enrich
        pool = np.flatnonzero(np.isnan(y) & ~is_te)
        top = pool[np.argsort(-s[pool], kind="stable")[:args.top_n]]
        est = _est_precision(s[top], curves[c])
        for rank, (g, p) in enumerate(zip(top, est), 1):
            candidates.append({"Category": c, "Rank": rank, "MSU_ID": inp.genes[g],
                               "MSU_annotation": annotation.get(inp.genes[g], ""), "Score": round(float(s[g]), 4),
                               "Precision_in_testing": round(float(p), 3),
                               "Evidence": _evidence(inp, g, y, c, enrich, symbol)})
        prog.update(done=fitted, note=f"category {ci + 1}/{len(modelled)}: {c} done", force=True)
    if not scores:
        raise MissingDependency("no category could be tested")

    val = pd.DataFrame(validation)
    save_csv(val, out / "function_validation.csv")
    save_csv(pd.DataFrame(candidates), out / "function_top_candidates.csv")
    names = list(scores)
    studied = np.zeros(inp.n, dtype=bool)
    studied[li] = True
    pred = pd.DataFrame({"MSU_ID": inp.genes,
                         "Symbol": [symbols.get(g, "") for g in inp.genes],
                         "Status": np.where(studied, "characterised (score from cross-validation)",
                                            np.where(is_te, "not characterised, TE-related", "not characterised"))})
    precision = {c: _est_precision(scores[c], curves[c]) for c in names}
    for c in names:
        pred[c] = np.round(scores[c], 4)
    calls, extra, best_c, best_p, evidence = [], [], [], [], []
    for i in range(inp.n):
        new = sorted(((float(precision[c][i]), c) for c in names if labels_of[c][i] != 1), reverse=True)
        best_c.append(new[0][1] if new and not is_te[i] else "")
        best_p.append(round(new[0][0], 3) if new and not is_te[i] else np.nan)
        found = [(p, c) for p, c in new if p >= args.call_precision] if not is_te[i] else []
        text = "; ".join(f"{c} ({p:.2f})" for p, c in found[:3])
        calls.append("" if studied[i] else text)
        extra.append(text if studied[i] else "")
        for p, c in found:       # the reasons behind every confident call (the cards show the best 3)
            evidence.append({"MSU_ID": inp.genes[i], "Category": c,
                             "Kind": "additional (gene already studied for something else)" if studied[i]
                             else "prediction", "Score": round(float(scores[c][i]), 4),
                             "Precision_in_testing": round(p, 3),
                             "Evidence": _evidence(inp, i, labels_of[c], c, enrich_of[c], symbol)})
    pred["Predicted_functions"] = calls
    pred["Suggested_additional_functions"] = extra
    pred["Best_new_category"] = best_c
    pred["Best_new_precision"] = best_p
    save_csv(pred, out / "function_predictions.csv")
    save_csv(pd.DataFrame(evidence, columns=["MSU_ID", "Category", "Kind", "Score", "Precision_in_testing", "Evidence"]),
             out / "function_evidence.csv")
    _function_full_from_step(args, inp, names, scores, precision, labels_of, curves, is_te, symbols, evidence)

    cv = val[val["Test"].str.endswith("cross-validation")]
    summary = {}
    log("function", f"{'category':30s}{'known':>7s}{'AUROC':>8s}{'AUPRC':>8s}{'random':>8s}  "
                    f"{'best single data type (AUPRC)':34s}{'later papers AUROC':>18s}")
    for c in names:
        rows = cv[cv["Category"] == c].set_index("Model")
        if ALL_DATA not in rows.index:
            continue
        main = rows.loc[ALL_DATA]
        single = rows.drop(index=ALL_DATA, errors="ignore")
        best = single["AUPRC"].astype(float).idxmax() if len(single) else None
        later = val[(val["Category"] == c) & val["Test"].str.startswith("papers up to") & (val["Model"] == ALL_DATA)]
        later_auc = float(later["AUROC"].iloc[0]) if len(later) else float("nan")
        best_txt = f"{best.replace(' only', '')} ({float(single.loc[best, 'AUPRC']):.2f})" if best else "-"
        log("function", f"{c:30s}{int(main['Known_genes_tested']):>7d}{float(main['AUROC']):>8.2f}"
                        f"{float(main['AUPRC']):>8.2f}{float(main['Share_known']):>8.2f}  {best_txt:34s}"
                        f"{_fmt(later_auc):>18s}")
        summary[c] = {"known_genes": int(main["Known_genes_tested"]), "cv_auroc": float(main["AUROC"]),
                      "cv_auprc": float(main["AUPRC"]), "share_known": float(main["Share_known"]),
                      "best_single_data_type": best, "later_papers_auroc": later_auc}
    n_calls = int((pred["Predicted_functions"] != "").sum())
    log("function", f"AUROC 0.5 = random, 1 = perfect; AUPRC is compared with 'random' (the share of known "
                    f"genes). {n_calls:,} uncharacterised genes have a call with precision in testing >= "
                    f"{args.call_precision:g} -> {out / 'function_predictions.csv'}; best candidates with the "
                    f"evidence -> {out / 'function_top_candidates.csv'}; all test results -> "
                    f"{out / 'function_validation.csv'}")
    update_summary(args.out_dir, "function", {
        "categories": summary, "data_types": [s[0] for s in sources], "time_cutoff": cutoff,
        "cv_folds": args.cv_folds, "genes_with_a_call": n_calls, "call_precision": args.call_precision})


# --------------------------------------------------------------------------------------------
# step 12: cards (one readable, evidence-backed function card per gene)
# --------------------------------------------------------------------------------------------
#
# Every number on a card is measured, not guessed: "precision in testing" is the share of genes
# that scored as high as this one in the tests and really were known examples; pathways come with
# the same kind of number, measured on genes whose pathways are known. A local language model
# (Ollama) can add a plain-language summary, but it only rephrases the card's own facts.

_GLOBAL_KEGG = re.compile(r"^osa01[12]\d\d$")      # overview maps (Metabolic pathways ...) say little


def reliability(p) -> str:
    if p is None or not np.isfinite(p):
        return "none"
    return "High" if p >= 0.7 else "Medium" if p >= 0.5 else "Low" if p >= 0.3 else "none"


def neighbourhood_kegg(n, neighbours, membership, names, min_count=2, max_p=0.01):
    """Pathways over-represented among a gene's co-expressed genes and STRING partners
    (hypergeometric test), with the precision such calls had on genes whose pathways are known.
    neighbours: CSR (indptr, idx) over n genes; membership: {gene index: set(pathway)}."""
    from scipy import sparse
    from scipy.stats import hypergeom
    paths = sorted({p for ps in membership.values() for p in ps})
    if not paths:
        return pd.DataFrame()
    col = {p: j for j, p in enumerate(paths)}
    rows = [g for g, ps in membership.items() for _ in ps]
    cols = [col[p] for g, ps in membership.items() for p in ps]
    M = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, len(paths)))
    indptr, idx = neighbours
    A = sparse.csr_matrix((np.ones(len(idx), dtype=np.float32), idx, indptr), shape=(n, n))
    A.data[:] = 1.0
    annotated = np.zeros(n, dtype=np.float32)
    annotated[list(membership)] = 1.0
    U, K = int(annotated.sum()), np.asarray(M.sum(axis=0)).ravel()
    counts = (A @ M).tocoo()
    n_annot = A @ annotated
    keep = counts.data >= min_count
    g, j, x = counts.row[keep], counts.col[keep], counts.data[keep]
    pval = hypergeom.sf(x - 1, U, K[j], n_annot[g])
    ok = pval <= max_p
    g, j, x, pval = g[ok], j[ok], x[ok], pval[ok]
    truth = np.asarray(M[g, j]).ravel() > 0
    known_gene = annotated[g] > 0
    # calibration on genes with known pathways: how often does a call this strong name a true one?
    order = np.argsort(pval[known_gene], kind="stable")
    hits = truth[known_gene][order]
    prec_curve = np.cumsum(hits) / np.arange(1, len(hits) + 1) if len(hits) else np.zeros(0)
    p_sorted = pval[known_gene][order]
    k = np.searchsorted(p_sorted, pval, side="right")
    k = np.clip(np.maximum(k, min(20, len(prec_curve))), 1, max(1, len(prec_curve)))
    precision = prec_curve[k - 1] if len(prec_curve) else np.full(len(pval), np.nan)
    table = pd.DataFrame({"gene": g, "Pathway_ID": [paths[i] for i in j],
                          "Pathway_name": [names.get(paths[i], "") for i in j], "Neighbours_in_pathway": x.astype(int),
                          "Annotated_neighbours": n_annot[g].astype(int), "P_value": pval,
                          "Precision_in_testing": np.round(precision, 3), "Already_annotated": truth,
                          "Gene_has_pathways": known_gene})
    return table.sort_values(["gene", "P_value"]).reset_index(drop=True)


def _ollama_summaries(cards: pd.DataFrame, args, categories) -> tuple:
    """Plain-language summaries from a local Ollama model, written only from each card's facts.
    Cached in FEATURES_DIR/llm_summaries.jsonl, so a stopped run continues where it was."""
    import requests
    try:
        session, base, model = _ollama_session(args)
    except MissingDependency as exc:
        log("cards", f"WARNING no summaries: {exc}")
        return {}, ""
    if args.llm_genes == "all":
        chosen = cards
    elif args.llm_genes == "predicted":
        chosen = cards[(cards["Predicted_functions"] != "") | (cards["Known_function_categories"] != "")]
    else:
        chosen = cards.sort_values("Confidence", ascending=False).head(int(args.llm_genes))
    cache_p = Path(args.features_dir) / "llm_summaries.jsonl"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_p.exists():
        for line in cache_p.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                cache[rec["key"]] = rec["text"]
            except (ValueError, KeyError):
                continue
    fields = [("Gene", lambda r: f"{r['MSU_ID']} ({r['Gene_symbol'] + ', ' if r['Gene_symbol'] else ''}"
                                 f"{r['Gene_name'] or 'no description'})"),
              ("Known from papers", lambda r: r["Known_function_categories"] or "nothing reported"),
              ("What the papers found", lambda r: r.get("Known_function_summary_LLM", "")),
              ("Predicted functions (precision measured on known genes)", lambda r: r["Predicted_functions"]
               or r["Suggested_additional_functions"] or "no confident prediction"),
              ("Reliability", lambda r: r["Reliability"]),
              ("Evidence for the top prediction", lambda r: r["Evidence_for_prediction"]),
              ("Co-expression", lambda r: r["Evidence_coexpression"]),
              ("TF binding", lambda r: r["Evidence_TF_binding"]),
              ("Protein relatives", lambda r: r["Evidence_homology"]),
              ("STRING partners", lambda r: r["Evidence_PPI"]),
              ("Pathways predicted from its neighbours", lambda r: r["Predicted_KEGG"])]
    rules = ("Write 2-3 plain sentences for a rice gene annotation table, using ONLY the facts below. Do not add "
             "any function, pathway, GO term, number or claim that is not in the facts. Keep the reliability word "
             "as given. If there is no confident prediction, say so. No lists, no headings.\n\n")
    summaries, new, started = {}, 0, time.time()   # gene -> (summary, check)
    keys = []
    for _, row in chosen.iterrows():
        facts = "\n".join(f"{label}: {get(row)}" for label, get in fields if get(row))
        keys.append(hashlib.sha1((model + "\n" + rules + facts).encode()).hexdigest())
    cached = sum(k in cache for k in keys)
    prog = Progress("cards", len(keys), "summaries", done=cached)
    with open(cache_p, "a", encoding="utf-8") as out:
        for _, row in chosen.iterrows():
            facts = "\n".join(f"{label}: {get(row)}" for label, get in fields if get(row))
            prompt = rules + facts
            key = hashlib.sha1((model + "\n" + prompt).encode()).hexdigest()
            if key not in cache:
                try:
                    resp = session.post(f"{base}/api/generate", timeout=(10, 600), json={
                        "model": model, "prompt": prompt, "stream": False,
                        "options": {"temperature": 0, "num_predict": 220, "num_ctx": 4096}})
                    resp.raise_for_status()
                    text = re.sub(r"<think>.*?</think>", "", str(resp.json().get("response", "")), flags=re.S)
                    cache[key] = re.sub(r"\s+", " ", text).strip()
                except (requests.RequestException, ValueError) as exc:
                    log("cards", f"WARNING Ollama stopped answering ({type(exc).__name__}); {len(summaries):,} "
                                 "summaries written. Run the cards step again to continue.")
                    break
                out.write(json.dumps({"key": key, "gene": row["MSU_ID"], "text": cache[key]}) + "\n")
                out.flush()
                new += 1
                prog.update(done=cached + new)
            summaries[row["MSU_ID"]] = (cache[key], _summary_check(cache[key], facts, categories))
    if new:
        _ollama_unload(session, base, model)
    return summaries, model


def _summary_check(text, facts, categories, where="not on the card") -> str:
    """Flags a summary that names a function category its facts never mention (a sign the model
    added something of its own)."""
    low, given = text.lower(), facts.lower()
    extra = [c for c in categories if re.search(rf"\b{re.escape(c.lower())}\b", low) and c.lower() not in given]
    return "ok" if not extra else "mentions " + ", ".join(extra) + f" ({where})"


USER_TABLE_COLUMNS = [
    "MSU_ID", "RAP_ID", "Gene_Name", "Gene_Family", "Evidence_Coex", "Evidence_TFBS", "Evidence_Phylogeny",
    "Evidence_PPI", "Known_Literature_Function", "Conf_Known_Function", "Omics_Derived_Novel_Function",
    "Conf_Novel_Function", "Legacy_GO", "De_Novo_GO", "Conf_GO", "Legacy_KEGG", "De_Novo_KEGG", "Conf_KEGG",
    "Confidence_Score_WECS", "Prediction_Reliability", "Prediction_Rationale", "Mapped_GO_ID", "Mapping_Conf_GO",
    "Mapped_KEGG_ID", "Mapping_Conf_KEGG"]


def _max_number(text, pattern) -> float:
    vals = [float(x) for x in re.findall(pattern, str(text))]
    return max(vals) if vals else np.nan


def user_table(cards: pd.DataFrame, out: Path, rap_go: dict) -> pd.DataFrame:
    """The cards in the column layout of the user's earlier annotation table. Every confidence is a
    measured precision (share of genes scoring this high that were known examples in testing), or for
    known functions the share of a gene's categories that both readings of its papers found."""
    llm = _read_out(out / "llm_gene_labels.csv")
    labels = _read_out(out / "function_labels.csv")
    both = {}
    quotes = {}
    if llm is not None and labels is not None:
        ok = llm["Reply_ok"] != "no" if "Reply_ok" in llm.columns else pd.Series(True, index=llm.index)
        model_of = {g: set(c for c in t.split("; ") if c) for g, t, o in zip(llm["MSU_ID"], llm["LLM_categories"], ok) if o}
        quotes = dict(zip(llm["MSU_ID"], llm.get("Supporting_quotes", pd.Series("", index=llm.index))))
        only = dict(zip(labels["MSU_ID"], labels.get("Found_only_by_language_model", pd.Series("", index=labels.index))))
        for g, cats in zip(labels["MSU_ID"], labels["Categories"]):
            known = [c for c in cats.split("; ") if c]
            if known and g in model_of:
                pattern = set(known) - set(c for c in only.get(g, "").split("; ") if c)
                both[g] = sum(1 for c in known if c in pattern and c in model_of[g]) / len(known)
    rows = []
    for r in cards.to_dict("records"):
        g = r["MSU_ID"]
        known = r["Known_function_categories"]
        lit = known
        if known and r.get("Known_function_summary_LLM"):
            lit += " - " + r["Known_function_summary_LLM"]
        elif known and r.get("Known_literature_keywords"):
            lit += " - papers: " + r["Known_literature_keywords"]
        novel = r["Predicted_functions"] or r.get("Suggested_additional_functions", "")
        conf_novel = r["Confidence"] if novel else ""
        if not novel and r.get("Best_new_function"):
            novel = f"no confident new function (best: {r['Best_new_function']}, precision {r['Confidence']})"
        conf_go = _max_number(r["Predicted_GO"], r"\((0(?:\.\d+)?|1(?:\.0+)?)\)")
        conf_kegg = _max_number(r["Predicted_KEGG"], r";\s*(0(?:\.\d+)?|1(?:\.0+)?)\)")
        vals = [v for v in (pd.to_numeric(r["Confidence"], errors="coerce") if r["Predicted_functions"]
                            or r.get("Suggested_additional_functions") else np.nan, conf_kegg) if np.isfinite(v)]
        best = max(vals) if vals else np.nan
        legacy_go = "; ".join(x for x in (
            f"UniProt: {r['Legacy_GO']}" if r["Legacy_GO"] else "",
            f"MSU GO slim (from Arabidopsis homologs): {r['GO_slim_MSU']}" if r.get("GO_slim_MSU") else "",
            f"RAP-DB: {rap_go[g]}" if rap_go.get(g) else "") if x)
        phylo = "; ".join(x for x in (r["Evidence_homology"],
                                      f"Arabidopsis homolog {r['Arabidopsis_homolog']}" if r.get("Arabidopsis_homolog") else "")
                          if x)
        rationale = r.get("Summary", "")
        if not rationale:
            if r["Reliability"] in ("High", "Medium", "Low") and r.get("Best_new_function") and r["Evidence_for_prediction"]:
                rationale = (f"{r['Best_new_function']}: genes scoring like this one were known examples "
                             f"{float(r['Confidence']):.0%} of the time in testing ({r['Reliability']}). Why: "
                             f"{r['Evidence_for_prediction'].split(': ', 1)[-1]}")
            elif known:
                rationale = f"studied: {known}; no confident additional function"
            else:
                rationale = "no confident prediction from the available data"
        name = " - ".join(x for x in (r["Gene_symbol"], r["Gene_name"]) if x)
        seq_name = r.get("Name_by_sequence", "") or ""
        rows.append({
            "MSU_ID": g, "RAP_ID": r["RAP_ID"] or (seq_name.split(":")[0] if seq_name.startswith("Os") else ""),
            "Gene_Name": name, "Gene_Family": r["Gene_family"], "Evidence_Coex": r["Evidence_coexpression"],
            "Evidence_TFBS": r["Evidence_TF_binding"], "Evidence_Phylogeny": phylo, "Evidence_PPI": r["Evidence_PPI"],
            "Known_Literature_Function": lit,
            "Conf_Known_Function": f"{both[g]:.2f}" if g in both else "",
            "Omics_Derived_Novel_Function": novel, "Conf_Novel_Function": conf_novel,
            "Legacy_GO": legacy_go, "De_Novo_GO": r["Predicted_GO"], "Conf_GO": "" if np.isnan(conf_go) else f"{conf_go:.3f}",
            "Legacy_KEGG": r["Legacy_KEGG"], "De_Novo_KEGG": r["Predicted_KEGG"],
            "Conf_KEGG": "" if np.isnan(conf_kegg) else f"{conf_kegg:.3f}",
            "Confidence_Score_WECS": "" if not np.isfinite(best) else f"{best:.3f}",
            "Prediction_Reliability": r["Reliability"] if r["Reliability"] != "none" else "not reliable",
            "Prediction_Rationale": rationale,
            "Mapped_GO_ID": "; ".join(dict.fromkeys(re.findall(r"GO:\d{7}", r["Predicted_GO"]))),
            "Mapping_Conf_GO": "exact (categories file)" if r["Predicted_GO"] else "",
            "Mapped_KEGG_ID": "; ".join(dict.fromkeys(re.findall(r"osa\d{5}", r["Predicted_KEGG"]))),
            "Mapping_Conf_KEGG": "exact (KEGG IDs)" if r["Predicted_KEGG"] else "",
            "Gene_symbol": r["Gene_symbol"], "Status": r["Status"], "Position": r.get("Position", ""),
            "Studied_genes_nearby": r.get("Studied_genes_nearby", ""),
            "Known_function_quotes": quotes.get(g, ""), "Name_by_sequence": r.get("Name_by_sequence", ""),
            "RAP_DB_description": r.get("RAP_DB_description", ""), "Arabidopsis_homolog": r.get("Arabidopsis_homolog", ""),
            "Coexpression_modules": r.get("Coexpression_modules", ""),
            "Strongest_coexpression_in": r.get("Strongest_coexpression_in", ""),
            "Module_regulator_candidates": r.get("Module_regulator_candidates", ""),
            "Summary_check": r.get("Summary_check", "")})
    return pd.DataFrame(rows)


def run_cards(args) -> None:
    out, feat = Path(args.out_dir), Path(args.features_dir)
    pred_p = out / "function_predictions.csv"
    if not pred_p.exists():
        raise MissingDependency("no function predictions yet; run the function step first")
    require_files("cards", [("gene BED file (run the bed step)", args.bed)])
    genes = read_bed(args.bed).drop_duplicates("Gene_ID")["Gene_ID"].tolist()
    index = {g: i for i, g in enumerate(genes)}
    n = len(genes)
    pred = pd.read_csv(pred_p, dtype=str, keep_default_na=False).set_index("MSU_ID").reindex(genes).fillna("")
    evidence = _read_out(out / "function_evidence.csv")
    best_evidence = {}
    if evidence is not None and len(evidence):
        ev = evidence.assign(_p=pd.to_numeric(evidence["Precision_in_testing"], errors="coerce"))
        ev = ev.sort_values(["MSU_ID", "_p"], ascending=[True, False]).drop_duplicates("MSU_ID")
        best_evidence = dict(zip(ev["MSU_ID"], ev["Category"] + ": " + ev["Evidence"]))
    cats = _read_out(out / "function_categories.csv")
    go_of = dict(zip(cats["Category"], cats["GO_terms"])) if cats is not None and "GO_terms" in cats else {}
    categories = list(cats["Category"]) if cats is not None else []
    val = _read_out(out / "function_validation.csv")
    tested = {}
    if val is not None and len(val):
        main = val[val["Model"] == ALL_DATA]
        for c, grp in main.groupby("Category"):
            cv = grp[grp["Test"].str.endswith("cross-validation")]
            later = grp[grp["Test"].str.startswith("papers up to")]
            parts = []
            if len(cv):
                parts.append(f"cross-validation AUROC {float(cv['AUROC'].iloc[0]):.2f}, AUPRC "
                             f"{float(cv['AUPRC'].iloc[0]):.2f} (random {float(cv['Share_known'].iloc[0]):.2f})")
            if len(later):
                parts.append(f"later papers AUROC {float(later['AUROC'].iloc[0]):.2f}")
            tested[c] = "; ".join(parts)

    labels = _read_out(out / "function_labels.csv")
    known_cats = dict(zip(labels["MSU_ID"], labels["Categories"])) if labels is not None else {}
    funrice = _read_out(out / "funricegenes_by_gene.csv")
    fr = funrice.set_index("MSU_ID") if funrice is not None else None
    symbols = {g: s.split(";")[0].strip() for g, s in zip(funrice["MSU_ID"], funrice["Gene_symbols"]) if s} \
        if funrice is not None else {}
    up = _read_out(out / "uniprot_by_gene.csv")
    loci = load_locus_info(args.locus_info) if Path(args.locus_info).exists() else pd.DataFrame(
        columns=["MSU_ID", "Annotation"])
    annotation = dict(zip(loci["MSU_ID"], loci["Annotation"]))
    idmap = _read_out(out / "id_map.csv")
    rap = idmap.groupby("MSU_ID")["RAP_ID"].agg(_join).to_dict() if idmap is not None else {}

    def sym(g):
        return symbols.get(g) or g

    def with_cats(g):
        c = known_cats.get(g, "")
        return f"{sym(g)} ({c})" if c else sym(g)

    cards = pd.DataFrame({"MSU_ID": genes})
    cards["RAP_ID"] = [rap.get(g, "") for g in genes]
    cards["Gene_symbol"] = [symbols.get(g, "") for g in genes]
    cards["Gene_name"] = [annotation.get(g, "") for g in genes]
    fam, pfam, legacy_go = {}, {}, {}
    if up is not None and len(up):
        grouped = up.groupby("MSU_ID")
        fam = grouped["Protein_families"].agg(_merge_lists).to_dict()
        if "Pfam" in up.columns:
            pfam = grouped["Pfam"].agg(_merge_lists).to_dict()
        if "GO_biological_process" in up.columns:
            both = up["GO_biological_process"].fillna("") + "; " + up["GO_molecular_function"].fillna("")
            legacy_go = both.groupby(up["MSU_ID"]).agg(_merge_lists).to_dict()
        names_up = grouped["Protein_name"].first().to_dict()
        cards["Gene_name"] = [annotation.get(g) or names_up.get(g, "") for g in genes]
    cards["Gene_family"] = ["; ".join(x for x in (fr.loc[g, "Gene_family"] if fr is not None and g in fr.index else "",
                                                  fam.get(g, "")) if x) for g in genes]
    status = pred["Status"].tolist()
    cards["Status"] = [s or "not characterised" for s in status]
    kw = {}
    if fr is not None:
        for g in genes:
            if g in fr.index and fr.loc[g, "Literature_keywords"]:
                words = fr.loc[g, "Literature_keywords"].split("; ")
                kw[g] = (", ".join(words[:8]) + (" ..." if len(words) > 8 else "")
                         + f" ({fr.loc[g, 'N_papers']} papers, {fr.loc[g, 'Paper_years']})")
    cards["Known_function_categories"] = [known_cats.get(g, "") for g in genes]
    cards["Known_literature_keywords"] = [kw.get(g, "") for g in genes]
    llm_lab = _read_out(out / "llm_gene_labels.csv")   # llm-labels step: one sentence on what the papers found
    read_by = dict(zip(llm_lab["MSU_ID"], llm_lab["Known_function_summary"])) \
        if llm_lab is not None and "Known_function_summary" in llm_lab else {}
    cards["Known_function_summary_LLM"] = [read_by.get(g, "") for g in genes]
    cards["Predicted_functions"] = pred["Predicted_functions"].tolist()
    cards["Suggested_additional_functions"] = pred["Suggested_additional_functions"].tolist() \
        if "Suggested_additional_functions" in pred else ""
    best_c = pred["Best_new_category"].tolist() if "Best_new_category" in pred else [""] * n
    best_p = pd.to_numeric(pred["Best_new_precision"], errors="coerce").to_numpy() \
        if "Best_new_precision" in pred else np.full(n, np.nan)
    cards["Best_new_function"] = best_c
    cards["Confidence"] = np.round(best_p, 3)
    cards["Reliability"] = [reliability(p) for p in best_p]
    cards["How_well_this_function_is_predicted"] = [tested.get(c, "") if c else "" for c in best_c]
    cards["Evidence_for_prediction"] = [best_evidence.get(g, "") for g in genes]

    # co-expression, tissue and treatment context
    co = ["" for _ in genes]
    cx = feat / "coexp.npz"
    if cx.exists():
        with np.load(cx, allow_pickle=False) as z:
            ids = [str(x) for x in z["gene_ids"]]
            nbr, r = z["neighbours"], z["correlation"].astype(np.float32)
            tn = [str(x) for x in z["tissue_names"]] if "tissue_names" in z.files else []
            T = z["tissue_means"] if tn else None
            rn = [str(x) for x in z["treatment_names"]] if "treatment_names" in z.files else []
            R = z["treatment_responses"] if rn else None
        for i, g in enumerate(ids):
            if g not in index:
                continue
            nb = [(float(r[i, k]), ids[j]) for k, j in enumerate(nbr[i]) if j >= 0]
            studied = [(v, h) for v, h in nb if h in known_cats]
            bits = []
            if nb:
                bits.append(f"{len(studied)} of its {len(nb)} most co-expressed genes are studied"
                            + (": " + ", ".join(f"{with_cats(h)} r={v:.2f}" for v, h in studied[:3]) if studied else ""))
            if T is not None and np.isfinite(T[i]).any():
                bits.append(f"highest in {tn[int(np.nanargmax(T[i]))]}")
            if R is not None and np.isfinite(R[i]).any():
                up_ = [(float(R[i, j]), rn[j]) for j in np.argsort(-np.nan_to_num(R[i], nan=-np.inf))[:2] if R[i, j] >= 1]
                down = [(float(R[i, j]), rn[j]) for j in np.argsort(np.nan_to_num(R[i], nan=np.inf))[:1] if R[i, j] <= -1]
                if up_:
                    bits.append("up under " + ", ".join(f"{t} (+{v:.1f})" for v, t in up_))
                if down:
                    bits.append("down under " + ", ".join(f"{t} ({v:.1f})" for v, t in down))
            co[index[g]] = "; ".join(bits)
    gm, cm = _read_out(out / "gene_modules.csv"), _read_out(out / "coexpression_modules.csv")
    mods_txt, strongest, regs_txt = ["" for _ in genes], ["" for _ in genes], ["" for _ in genes]
    if gm is not None and len(gm):
        reg_of = {}
        if cm is not None:
            for mname, txt in zip(cm["Module"], cm["Candidate_regulators"]):
                if txt:
                    reg_of[mname] = txt.split(" | ")[0].split(":")[0]
        tissues_m = [c[:-len("_module")] for c in gm.columns if c.endswith("_module")]
        for row in gm.to_dict("records"):
            g = row["MSU_ID"]
            if g not in index:
                continue
            i = index[g]
            ms = [(t, row[f"{t}_module"], row.get(f"{t}_kME", "")) for t in tissues_m if row.get(f"{t}_module")]
            mods_txt[i] = "; ".join(f"{m} (kME {k})" if k != "" else m for _, m, k in ms)
            strongest[i] = row.get("Strongest_coexpression_in", "")
            regs_txt[i] = "; ".join(f"{m}: {reg_of[m]}" for _, m, _ in ms if m in reg_of)
            extra_bits = ([f"modules: {mods_txt[i]}"] if mods_txt[i] else []) \
                + ([f"most co-expressed in {strongest[i]}"] if strongest[i] else []) \
                + ([f"partners shared between tissues {row['Partners_shared_between_tissues']}"]
                   if row.get("Partners_shared_between_tissues", "") != "" else [])
            if extra_bits:
                co[i] = "; ".join(x for x in [co[i]] + extra_bits if x)
    cards["Evidence_coexpression"] = co
    cards["Coexpression_modules"] = mods_txt
    cards["Strongest_coexpression_in"] = strongest
    cards["Module_regulator_candidates"] = regs_txt

    # TF binding: strong sites of rice TFs (with what those TFs are known for), else of JASPAR motifs
    tfb = ["" for _ in genes]
    mh = feat / "motif_hits.npz"
    if mh.exists():
        with np.load(mh, allow_pickle=False) as z:
            ids = [str(x) for x in z["gene_ids"]]
            strong = z["counts_strong"] if "counts_strong" in z.files else z["counts"]
            source = [str(s) for s in z["motif_source"]] if "motif_source" in z.files else [JASPAR_SOURCE] * strong.shape[1]
            tfg = [str(s) for s in z["motif_tf_genes"]] if "motif_tf_genes" in z.files else [""] * strong.shape[1]
            mnames = [str(s) for s in z["motif_names"]]
            family = dict(zip((str(x) for x in z["tf_family_genes"]), (str(x) for x in z["tf_family_names"]))) \
                if "tf_family_genes" in z.files else {}
        rice = [m for m, s in enumerate(source) if s == RICE_TF_SOURCE and tfg[m]]
        cols_ = rice or list(range(strong.shape[1]))
        for i, g in enumerate(ids):
            if g not in index:
                continue
            hits = sorted(((int(strong[i, m]), m) for m in cols_ if strong[i, m] > 0), reverse=True)[:5]
            if not hits:
                continue
            if rice:
                parts = []
                for c, m in hits:
                    label = ", ".join(with_cats(t) + (f" [{family[t]}]" if family.get(t) else "")
                                      for t in tfg[m].split(";")[:2])
                    parts.append(f"{label} x{c}")
                tfb[index[g]] = "strong sites of " + "; ".join(parts)
            else:
                tfb[index[g]] = "strong sites of " + ", ".join(f"{mnames[m]} x{c}" for c, m in hits)
    cards["Evidence_TF_binding"] = tfb

    # protein relatives: domains, the closest studied relatives by BLAST, the most similar studied
    # proteins by ESM-2 (centred cosine)
    hom = [("Pfam " + pfam[g]) if pfam.get(g) else "" for g in genes]
    pm = _read_out(out / "protein_matches.csv")
    if pm is not None and len(pm):
        pm = pm.set_index("MSU_ID")
        for k, g in enumerate(genes):
            if g in pm.index and pm.at[g, "Closest_studied_relatives"]:
                text = "BLAST: " + pm.at[g, "Closest_studied_relatives"]
                hom[k] = f"{hom[k]}; {text}" if hom[k] else text
        by_seq = []
        for k, g in enumerate(genes):
            name = ""
            if g in pm.index:
                row = pm.loc[g]
                if row["RAP_ID_by_sequence"]:
                    bits = [x for x in (row["RAP_symbols"].split("; ")[0] if row["RAP_symbols"] else "",
                                        row["RAP_description"]) if x]
                    name = f"{row['RAP_ID_by_sequence']}: {' - '.join(bits)}" if bits else row["RAP_ID_by_sequence"]
                elif row["Closest_relatives"]:
                    name = "similar to " + row["Closest_relatives"].split("; ")[0]
                if not cards.at[k, "Gene_symbol"] and row["RAP_symbols"]:
                    cards.at[k, "Gene_symbol"] = row["RAP_symbols"].split("; ")[0]
                if _VAGUE_NAME.match(cards.at[k, "Gene_name"] or "") and row["RAP_description"] \
                        and not _VAGUE_NAME.match(row["RAP_description"]):
                    cards.at[k, "Gene_name"] = row["RAP_description"]
            by_seq.append(name)
        cards["Name_by_sequence"] = by_seq
    cache = load_vector_cache(feat / "esm")
    if cache is not None and known_cats:
        ids, X = cache
        X = X - X.mean(axis=0, keepdims=True)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        ref = [i for i, g in enumerate(ids) if known_cats.get(g)]
        if ref:
            Rm = X[ref]
            for b0 in range(0, len(ids), 4096):
                S = X[b0:b0 + 4096] @ Rm.T
                for row, i in enumerate(range(b0, min(b0 + 4096, len(ids)))):
                    if ids[i] not in index:
                        continue
                    best = [j for j in np.argsort(-S[row])[:4] if ids[ref[j]] != ids[i]][:3]
                    text = "most similar studied proteins (ESM-2): " + ", ".join(
                        f"{with_cats(ids[ref[j]])} {S[row, j]:.2f}" for j in best)
                    k = index[ids[i]]
                    hom[k] = f"{hom[k]}; {text}" if hom[k] else text
    cards["Evidence_homology"] = hom

    # STRING partners (without text-mining / database evidence)
    ppi_txt, nb_lists = ["" for _ in genes], [set() for _ in genes]
    ep = feat / "ppi_edges.tsv.gz"
    if ep.exists():
        e = pd.read_csv(ep, sep="\t", dtype={"gene_a": str, "gene_b": str})
        partners = defaultdict(list)
        for a, b, s in zip(e["gene_a"], e["gene_b"], e["score"]):
            if a in index and b in index:
                partners[a].append((float(s), b))
                partners[b].append((float(s), a))
        for g, lst in partners.items():
            lst.sort(reverse=True)
            studied = [x for x in lst if x[1] in known_cats]
            shown = (studied[:3] + [x for x in lst if x[1] not in known_cats][:2])[:5]
            ppi_txt[index[g]] = f"{len(lst)} partners; " + ", ".join(f"{with_cats(h)} {v:.2f}" for v, h in shown)
            nb_lists[index[g]].update(index[h] for _, h in lst)
    cards["Evidence_PPI"] = ppi_txt
    if cx.exists():   # pathway neighbours: STRING partners and clearly co-expressed genes
        with np.load(cx, allow_pickle=False) as z:
            ids = [str(x) for x in z["gene_ids"]]
            nbr, r = z["neighbours"], z["correlation"].astype(np.float32)
        for i, g in enumerate(ids):
            if g in index:
                nb_lists[index[g]].update(index[ids[j]] for j, v in zip(nbr[i], r[i])
                                          if j >= 0 and v >= args.kegg_min_r and ids[j] in index)

    # GO: what the literature-based annotation says (UniProt) and what the predictions imply
    cards["Legacy_GO"] = [legacy_go.get(g, "") for g in genes]
    pgo = []
    for text in pred["Predicted_functions"].tolist():
        items = []
        for part in [p for p in text.split("; ") if p]:
            m = re.match(r"(.+) \(([\d.]+)\)$", part)
            if m and go_of.get(m.group(1)):
                items.append(f"{go_of[m.group(1)]} ({m.group(2)})")
        pgo.append("; ".join(items))
    cards["Predicted_GO"] = pgo

    # KEGG: known pathways, and pathways enriched among the gene's neighbours (with measured precision)
    kegg = _read_out(out / "kegg_pathways_by_gene.csv")
    legacy_k, pk = ["" for _ in genes], ["" for _ in genes]
    if kegg is not None and len(kegg):
        kegg = kegg[~kegg["Pathway_ID"].map(lambda p: bool(_GLOBAL_KEGG.match(p)))]
        names_k = dict(zip(kegg["Pathway_ID"], kegg["Pathway_name"]))
        member = defaultdict(set)
        for g, p in zip(kegg["MSU_ID"], kegg["Pathway_ID"]):
            if g in index:
                member[index[g]].add(p)
        for g_i, ps in member.items():
            legacy_k[g_i] = "; ".join(f"{names_k.get(p) or p} ({p})" for p in sorted(ps))
        indptr = np.concatenate([[0], np.cumsum([len(s) for s in nb_lists])]).astype(np.int64)
        idx = np.array([j for s in nb_lists for j in sorted(s)], dtype=np.int64)
        table = neighbourhood_kegg(n, (indptr, idx), member, names_k)
        if len(table):
            new = table[~table["Already_annotated"] & (table["Precision_in_testing"] >= 0.3)]
            for g_i, grp in new.groupby("gene"):
                pk[g_i] = "; ".join(f"{nm or pid} ({pid}; {pr:.2f})" for pid, nm, pr in
                                    grp[["Pathway_ID", "Pathway_name", "Precision_in_testing"]].head(3).itertuples(index=False))
            save_csv(table.assign(MSU_ID=[genes[i] for i in table["gene"]]).drop(columns="gene"),
                     out / "kegg_neighbourhood_predictions.csv")
            calib = table[table["Gene_has_pathways"]].sort_values("P_value")["Already_annotated"]
            log("cards", f"pathways from neighbours: {int((~table['Already_annotated']).sum()):,} new gene-pathway "
                         f"calls (p <= 0.01); on genes with known pathways, the strongest 100 calls were right "
                         f"{calib.head(100).mean():.0%} of the time (all: {calib.mean():.0%})")
    cards["Legacy_KEGG"] = legacy_k
    cards["Predicted_KEGG"] = pk

    # RAP-DB names (output only), MSU GO slim, Arabidopsis homologs, studied genes nearby
    ra = rap_annotation_table(args)
    by_seq_rap = {}
    if pm is not None and len(pm):
        by_seq_rap = {g: r for g, r in zip(pm.index, pm["RAP_ID_by_sequence"]) if r}
    if ra is not None and len(ra):
        rai = ra.set_index("RAP_ID")
        rap_go = {}
        for k, g in enumerate(genes):
            ids_ = [x for x in re.split(r";\s*", cards.at[k, "RAP_ID"]) if x] or ([by_seq_rap[g]] if g in by_seq_rap else [])
            ids_ = [x for x in ids_ if x in rai.index]
            if not ids_:
                continue
            row = rai.loc[ids_[0]]
            if not cards.at[k, "Gene_symbol"] and row["Symbols"]:
                cards.at[k, "Gene_symbol"] = row["Symbols"].split("; ")[0]
            if _VAGUE_NAME.match(cards.at[k, "Gene_name"] or "") and row["Description"] \
                    and not _VAGUE_NAME.match(row["Description"]):
                cards.at[k, "Gene_name"] = row["Description"]
            if row["GO"]:
                rap_go[g] = row["GO"]
        cards["RAP_DB_description"] = ["" for _ in genes]
        for k, g in enumerate(genes):
            ids_ = [x for x in re.split(r";\s*", cards.at[k, "RAP_ID"]) if x in rai.index] or \
                ([by_seq_rap[g]] if by_seq_rap.get(g) in rai.index else [])
            if ids_:
                cards.at[k, "RAP_DB_description"] = rai.at[ids_[0], "Description"]
    else:
        rap_go = {}
    slim_txt, homolog_txt = ["" for _ in genes], ["" for _ in genes]
    if args.go_slim and Path(args.go_slim).exists():
        terms, term_names, homologs = load_go_slim(args.go_slim)
        for k, g in enumerate(genes):
            if terms.get(g):
                slim_txt[k] = "; ".join(f"{term_names.get(t, ('', ''))[1]} ({t})" for t in sorted(terms[g]))
            if homologs.get(g):
                homolog_txt[k] = ", ".join(sorted(homologs[g])[:3])
    cards["GO_slim_MSU"] = slim_txt
    cards["Arabidopsis_homolog"] = homolog_txt
    nearby = ["" for _ in genes]
    bed = read_bed(args.bed).drop_duplicates("Gene_ID")
    if known_cats:
        csr, _, _ = chromosome_neighbours(bed, index, args.chrom_window)
        indptr, nbr, w = csr
        for k in range(n):
            hits = sorted(((float(w[j]), int(nbr[j])) for j in range(indptr[k], indptr[k + 1])
                           if known_cats.get(genes[int(nbr[j])])), reverse=True)
            if hits:
                nearby[k] = "; ".join(f"{with_cats(genes[j])} {(1 / v - 1) * 20:.0f} kb" for v, j in hits[:3])
    cards["Studied_genes_nearby"] = nearby
    where = {g: f"{c}:{s0 + 1}-{e}" for g, c, s0, e in zip(bed["Gene_ID"], bed["Chrom"], bed["Start0"], bed["End"])}
    cards["Position"] = [where.get(g, "") for g in genes]

    if args.llm_model:
        summaries, model = _ollama_summaries(cards, args, categories)
        if summaries:
            cards["Summary"] = [summaries[g][0] if g in summaries else "" for g in genes]
            cards["Summary_check"] = [summaries[g][1] if g in summaries else "" for g in genes]
            cards["Summary_written_by"] = [model if g in summaries else "" for g in genes]
            flagged = int(cards["Summary_check"].str.startswith("mentions").sum())
            log("cards", f"{len(summaries):,} summaries from {model}"
                         + (f"; {flagged} mention a function that is not on the card (see Summary_check)" if flagged else ""))
    save_csv(cards, out / "gene_function_cards.csv")
    table = user_table(cards, out, rap_go)
    save_csv(table, out / "gene_function_table.csv")
    log("cards", f"the same in your table layout ({len(USER_TABLE_COLUMNS)} columns, then extra ones) -> "
                 f"{out / 'gene_function_table.csv'}")
    counts = cards["Reliability"].value_counts().to_dict()
    log("cards", f"{n:,} gene cards -> {out / 'gene_function_cards.csv'}; best new function per gene: "
                 + ", ".join(f"{k} {counts.get(k, 0):,}" for k in ("High", "Medium", "Low"))
                 + " (High = genes scoring like this were known examples >= 70% of the time in testing)")
    update_summary(args.out_dir, "cards", {"genes": n, "reliability": counts, "llm_model": args.llm_model or None})


# --------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------

def _read_out(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False) if Path(path).exists() else None


_BOOKKEEPING_KEYWORDS = {"Reference proteome", "3D-structure"}  # UniProt keywords that say nothing about biology
_LOCUS_LIKE = re.compile(r"^(Os\d{2}[gt]\d{7}|LOC_Os|OSNPB_|OsJ_|OsI_|OSJNB|OJ\d|[PB]\d{4}[A-H]\d{2})", re.I)
REPORT_COLUMNS = [
    "Chrom", "Start", "End", "Strand",
    "Gene_symbols", "Annotation", "Protein_name", "Gene_family", "Is_TE",
    "Characterized_in_literature", "N_papers", "Paper_years", "Literature_keywords",
    "Known_function_categories", "Predicted_functions",
    "UniProt_reviewed", "UniProt_best_annotation_score", "UniProt_keywords", "Protein_families", "Pfam_domains",
    "GO_biological_process", "GO_molecular_function", "GO_cellular_component",
    "Function", "Tissue_specificity", "Induction", "UniProt_accessions", "N_UniProt",
    "RAP_IDs", "NCBI_GeneIDs", "KEGG_pathway_IDs", "KEGG_pathways", "N_KEGG_pathways",
    "Expression_data", "Predicted_mean_expression",
]


def _merge_lists(values, drop=frozenset()) -> str:
    """Union of ';'-separated lists (UniProt keywords, GO terms, families) over a gene's entries."""
    items = {part.strip(): None for v in values for part in re.split(r";\s*", str(v))}
    return "; ".join(sorted(p for p in items if p and p not in drop))


def _clean_comment(text) -> str:
    """'FUNCTION: Binds X. {ECO:0000269|PubMed:1}' -> 'Binds X.' (evidence tags and labels removed)."""
    text = re.sub(r"\s*\{ECO:[^}]*\}", "", str(text))
    text = re.sub(r"\b(FUNCTION|TISSUE SPECIFICITY|INDUCTION):\s*", "", text)
    text = re.sub(r"\.(\s*\.)+", ".", text)  # UniProt puts a full stop after the evidence tag too
    return re.sub(r"\s+", " ", text).strip(" ;")


def _symbols(*cells) -> str:
    names = {}
    for cell in cells:
        for name in re.split(r";\s*", str(cell)):
            name = name.strip()
            if name and not _LOCUS_LIKE.match(name):
                names[name] = None
    return "; ".join(names)


def run_report(args) -> None:
    out = Path(args.out_dir)
    have_loci, have_bed = Path(args.locus_info).exists(), Path(args.bed).exists()
    if not have_loci and not have_bed:
        raise PipelineError("report: needs the MSU locus info file or the gene BED file")
    loci = load_locus_info(args.locus_info) if have_loci else pd.DataFrame(columns=["MSU_ID"])
    bed = read_bed(args.bed).drop_duplicates("Gene_ID") if have_bed else None
    order = list(loci["MSU_ID"])
    if bed is not None:
        order += [g for g in bed["Gene_ID"] if g not in set(order)]
    base = loci.set_index("MSU_ID").reindex(order).fillna("")
    for col in ["Chrom", "Start", "End", "Strand", "Annotation", "Is_TE"]:
        if col not in base:
            base[col] = ""
    if bed is not None:  # gene-span coordinates from the GFF, 1-based like a genome browser
        coords = {g: (c, str(s + 1), str(e), st) for c, s, e, g, st in bed.itertuples(index=False)}
        for k, col in enumerate(["Chrom", "Start", "End", "Strand"]):
            base[col] = [coords[g][k] if g in coords else v for g, v in zip(base.index, base[col])]

    table = base[["Chrom", "Start", "End", "Strand", "Annotation", "Is_TE"]].copy()
    missing_parts = []
    idmap = _read_out(out / "id_map.csv")
    if idmap is not None:
        table["RAP_IDs"] = table.index.map(idmap.groupby("MSU_ID")["RAP_ID"].agg(_join)).fillna("")
        table["NCBI_GeneIDs"] = table.index.map(idmap.groupby("MSU_ID")["NCBI_GeneID"].agg(_join)).fillna("")
    else:
        missing_parts.append("ID map (integrate step)")
    kegg = _read_out(out / "kegg_pathways_by_gene.csv")
    if kegg is not None:  # names listed in the same order as the IDs
        grouped = kegg.sort_values(["MSU_ID", "Pathway_ID"]).groupby("MSU_ID")
        table["KEGG_pathway_IDs"] = table.index.map(grouped["Pathway_ID"].agg("; ".join)).fillna("")
        table["KEGG_pathways"] = table.index.map(
            grouped["Pathway_name"].agg(lambda s: "; ".join(n for n in s if n))).fillna("")
        table["N_KEGG_pathways"] = table.index.map(grouped["Pathway_ID"].nunique()).fillna(0).astype(int)
    else:
        missing_parts.append("KEGG pathways (integrate step)")
    uniprot = _read_out(out / "uniprot_by_gene.csv")
    uniprot_symbols = {}
    if uniprot is not None:
        for col in UNIPROT_INFO:  # files from older versions lack some columns
            if col not in uniprot.columns:
                uniprot[col] = ""
        grouped = uniprot.groupby("MSU_ID")
        table["UniProt_accessions"] = table.index.map(grouped["UniProt_accession"].agg(_join)).fillna("")
        table["N_UniProt"] = table.index.map(grouped["UniProt_accession"].nunique()).fillna(0).astype(int)
        # curated (Swiss-Prot) entry or not, and UniProt's 1-5 annotation score: low = poorly characterised
        reviewed = grouped["Reviewed"].agg(lambda s: "yes" if s.str.lower().eq("reviewed").any() else "no")
        table["UniProt_reviewed"] = table.index.map(reviewed).fillna("")
        score = pd.to_numeric(uniprot["Annotation_score"], errors="coerce").groupby(uniprot["MSU_ID"]).max()
        table["UniProt_best_annotation_score"] = ["" if pd.isna(v) else f"{v:g}"
                                                  for v in table.index.map(score)]
        # descriptions from the best-described entry (reviewed first, then highest annotation score)
        ranked = uniprot.assign(_rev=uniprot["Reviewed"].str.lower().eq("reviewed"),
                                _score=pd.to_numeric(uniprot["Annotation_score"], errors="coerce").fillna(0))
        best = (ranked.sort_values(["MSU_ID", "_rev", "_score"], ascending=[True, False, False])
                      .drop_duplicates("MSU_ID").set_index("MSU_ID"))
        table["Protein_name"] = table.index.map(best["Protein_name"]).fillna("")
        for col in ("Function", "Tissue_specificity", "Induction"):
            table[col] = table.index.map(best[col].map(_clean_comment)).fillna("")
        # keyword and GO lists merged over all of the gene's entries
        table["UniProt_keywords"] = table.index.map(
            grouped["Keywords"].agg(lambda s: _merge_lists(s, _BOOKKEEPING_KEYWORDS))).fillna("")
        for col in ("Protein_families", "GO_biological_process", "GO_molecular_function", "GO_cellular_component"):
            table[col] = table.index.map(grouped[col].agg(_merge_lists)).fillna("")
        table["Pfam_domains"] = table.index.map(grouped["Pfam"].agg(_merge_lists)).fillna("")
        uniprot_symbols = grouped["Gene_primary"].agg(lambda s: "; ".join(s)).to_dict()
    else:
        missing_parts.append("UniProt links (download + integrate steps)")

    funrice = _read_out(out / "funricegenes_by_gene.csv")
    funrice_symbols = {}
    if funrice is not None:
        funrice = funrice.set_index("MSU_ID")
        for col in ("Gene_family", "Literature_keywords", "Paper_years"):
            table[col] = table.index.map(funrice[col]).fillna("")
        table["Characterized_in_literature"] = table.index.map(funrice["Characterized_in_literature"]).fillna("no")
        table["N_papers"] = table.index.map(pd.to_numeric(funrice["N_papers"])).fillna(0).astype(int)
        funrice_symbols = funrice["Gene_symbols"].to_dict()
    else:
        missing_parts.append("funRiceGenes literature (integrate step with the funRiceGenes tables)")
    table["Gene_symbols"] = [_symbols(funrice_symbols.get(g, ""), uniprot_symbols.get(g, "")) for g in table.index]
    labels = _read_out(out / "function_labels.csv")
    if labels is not None:
        table["Known_function_categories"] = table.index.map(labels.set_index("MSU_ID")["Categories"]).fillna("")
    fpred = out / "function_predictions.csv"
    if fpred.exists():
        calls = pd.read_csv(fpred, dtype=str, keep_default_na=False, usecols=["MSU_ID", "Predicted_functions"])
        table["Predicted_functions"] = table.index.map(calls.set_index("MSU_ID")["Predicted_functions"]).fillna("")
    else:
        missing_parts.append("function predictions (labels + function steps)")

    measured_p, preds_p = out / "measured_genes.txt", out / "unannotated_predictions.csv"
    if measured_p.exists() and preds_p.exists():
        measured = set(measured_p.read_text(encoding="utf-8").split())
        preds = pd.read_csv(preds_p, index_col=0)
        preds.index = preds.index.astype(str)
        pred_mean = preds.mean(axis=1)
        table["Expression_data"] = ["measured" if g in measured else "predicted" if g in pred_mean.index else ""
                                    for g in table.index]
        table["Predicted_mean_expression"] = table.index.map(pred_mean).round(3)
    else:
        missing_parts.append("expression predictions (embed + train steps)")

    table = table[[c for c in REPORT_COLUMNS if c in table.columns]]
    table.index.name = "MSU_ID"
    save_csv(table.reset_index(), out / "rice_gene_master_table.csv")
    log("report", f"{len(table):,} loci -> {out / 'rice_gene_master_table.csv'}")
    if missing_parts:
        log("report", "not included yet: " + "; ".join(missing_parts))
    update_summary(args.out_dir, "report", {"loci": len(table), "not_included": missing_parts})


# --------------------------------------------------------------------------------------------
# search the master table
# --------------------------------------------------------------------------------------------

SEARCH_COLUMNS = ["Gene_symbols", "Annotation", "Protein_name", "Gene_family", "Literature_keywords",
                  "Known_function_categories", "Predicted_functions", "UniProt_keywords", "Protein_families",
                  "Pfam_domains", "GO_biological_process", "GO_molecular_function", "Function",
                  "Tissue_specificity", "Induction", "KEGG_pathways"]


def run_search(args) -> None:
    if not args.query:
        raise PipelineError('search: give words to look for, e.g. --query "blast resistance" '
                            '(use | for "or": --query "blast|sheath blight")')
    path = Path(args.out_dir) / "rice_gene_master_table.csv"
    require_files("search", [("master table (run the report step)", path)])
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    try:
        pattern = re.compile(args.query, flags=re.IGNORECASE)
    except re.error:
        pattern = re.compile(re.escape(args.query), flags=re.IGNORECASE)
    columns = [c for c in SEARCH_COLUMNS if c in table.columns]
    hits = pd.DataFrame({c: table[c].map(lambda text: bool(pattern.search(text))) for c in columns})
    found = hits.any(axis=1)
    result = table[found].copy()
    result.insert(1, "Matched_in", ["; ".join(c for c in columns if row[c]) for _, row in hits[found].iterrows()])
    slug = re.sub(r"[^A-Za-z0-9]+", "_", args.query).strip("_")[:40] or "query"
    out_path = Path(args.out_dir) / f"search_{slug}.csv"
    save_csv(result, out_path)
    log("search", f"{len(result):,} genes match '{args.query}' -> {out_path}")
    for _, row in result.head(15).iterrows():
        label = row.get("Gene_symbols") or row.get("Protein_name") or row.get("Annotation", "")
        log("search", f"  {row['MSU_ID']:16s} {str(label)[:40]:40s} {row['Matched_in']}")
    if len(result) > 15:
        log("search", f"  ... {len(result) - 15:,} more in the file")


# --------------------------------------------------------------------------------------------
# selftest: do the GPU models load and run here?
# --------------------------------------------------------------------------------------------

def run_selftest(args) -> None:
    """Load OGR and ESM-2 exactly as the embed and protein-embed steps do, run them on random test
    sequences, and report speed, GPU memory and the expected time for all genes."""
    rng = np.random.default_rng(0)
    failed, tested = [], 0
    n_genes = len(read_bed(args.bed).drop_duplicates("Gene_ID")) if Path(args.bed).exists() else 55986
    try:
        import torch
        cuda = torch.cuda.is_available()
        log("selftest", f"PyTorch {torch.__version__}; GPU: "
                        + (f"{torch.cuda.get_device_name(0)}" if cuda else "none visible (CPU only: very slow)"))
    except ImportError:
        torch, cuda = None, False

    def peak():
        return f", GPU memory peak {torch.cuda.max_memory_allocated() / 1024 ** 3:.1f} GB" if cuda else ""

    reason = OGREncoder.unavailable(args.model_dir)
    if reason:
        log("selftest", f"OGR: not tested ({reason})")
    else:
        try:
            t0 = time.time()
            tested += 1
            enc = OGREncoder(args.model_dir, args.device, args.dtype, args.attn)
            log("selftest", f"OGR: loaded from {args.model_dir} in {time.time() - t0:.0f} s")
            dt = None
            for length in sorted({2048, args.context_length}):   # the first run also warms the GPU up
                seq = "".join(rng.choice(list("ACGT"), length))
                region = (max(0, length // 2 - PROMOTER_UP), min(length, length // 2 + PROMOTER_DOWN))
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                t1 = time.time()
                vec = np.asarray(enc([seq], [region]))
                dt = time.time() - t1
                ok = vec.ndim == 2 and vec.shape[0] == 1 and bool(np.isfinite(vec).all())
                log("selftest", f"OGR: one {length:,} bp window in {dt:.2f} s -> {vec.shape[-1]} numbers"
                                + ("" if ok else " (NOT all finite numbers!)") + peak())
                if not ok:
                    failed.append("OGR output")
            log("selftest", f"OGR: the embed step should take about {dt * n_genes / 3600:.1f} h for {n_genes:,} "
                            f"genes at {args.context_length:,} bp (it can be stopped and resumed)")
            del enc
        except Exception as exc:  # report and go on to the next model
            failed.append("OGR")
            log("selftest", f"OGR FAILED: {type(exc).__name__}: {str(exc)[:600]}")
        if cuda:
            torch.cuda.empty_cache()

    reason = ESMEncoder.unavailable(args.esm_model)
    if reason:
        log("selftest", f"ESM-2: not tested ({reason})")
    else:
        try:
            t0 = time.time()
            tested += 1
            enc = ESMEncoder(args.esm_model, args.device, args.dtype)
            log("selftest", f"ESM-2: loaded {args.esm_model} in {time.time() - t0:.0f} s "
                            "(the first time it is downloaded)")
            rate = None
            for n in (300, 2 * enc.max_len + 50):
                protein = "M" + "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), n - 1))
                pieces = [protein[k:k + enc.max_len] for k in range(0, len(protein), enc.max_len)]
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                t1 = time.time()
                vecs = np.asarray(enc(pieces))
                dt = time.time() - t1
                rate = len(protein) / max(dt, 1e-6)
                ok = vecs.shape[0] == len(pieces) and bool(np.isfinite(vecs).all())
                log("selftest", f"ESM-2: protein of {len(protein):,} amino acids ({len(pieces)} piece(s)) in "
                                f"{dt:.2f} s -> {vecs.shape[-1]} numbers" + ("" if ok else " (NOT all finite!)") + peak())
                if not ok:
                    failed.append("ESM-2 output")
            if Path(args.proteins).exists() and rate:
                total = sum(len(s) for s in read_proteins(args.proteins).values())
                log("selftest", f"ESM-2: the protein-embed step should take roughly {total / rate / 3600:.1f} h "
                                f"for {total:,} amino acids (faster in batches)")
            del enc
        except Exception as exc:
            failed.append("ESM-2")
            log("selftest", f"ESM-2 FAILED: {type(exc).__name__}: {str(exc)[:600]}")
    if failed:
        raise PipelineError("selftest: " + ", ".join(failed) + " failed (see the messages above)")
    log("selftest", "both models work" if tested == 2 else "the model that could be tested works" if tested
        else "nothing could be tested on this machine (see the reasons above)")


# --------------------------------------------------------------------------------------------
# check: which files and packages are present
# --------------------------------------------------------------------------------------------

MSU_SITE = "MSU RGAP downloads (rice.uga.edu/download_osa1r7.shtml)"


def run_check(args) -> None:
    print(f"rice_pipeline {__version__}")
    inputs = [  # label, path, used by, where it comes from, made by a step?, required?
        ("MSU locus info", args.locus_info, "integrate, report",
         f"{MSU_SITE}: osa1_r7.locus_brief_info.txt.gz", False, True),
        ("RAP-DB <-> MSU IDs", args.rap_msu, "integrate, train",
         "RAP-DB downloads (rapdb.dna.naro.go.jp): RAP-MSU ID table", False, True),
        ("MSU gene annotation", args.gff, "bed, proteins", f"{MSU_SITE}: osa1_r7.all_models.gff3.gz", False, True),
        ("genome FASTA", args.genome, "embed, train, motifs, proteins", f"{MSU_SITE}: osa1_r7.asm.fa.gz", False, True),
        ("expression table", args.expression, "train, coexp", "your RNA-seq table, genes x experiments", False, True),
        ("experiment names", args.metadata, "train, coexp",
         "your sheet with 'Experiment ID' and 'Experiment name'", False, False),
        ("OGR model", str(Path(args.model_dir) / "config.json"), "embed",
         f"hf download {OGR_HF_REPO} --local-dir {args.model_dir}", False, True),
        ("KEGG gene -> pathway", args.kegg_links, "integrate", "download step (KEGG)", True, True),
        ("KEGG pathway names", args.kegg_names, "integrate", "download step (KEGG)", True, False),
        ("RAP -> NCBI GeneID", args.rap_ncbi, "integrate", "download step (Ensembl Plants BioMart)", True, True),
        ("UniProt rice entries", args.uniprot_tsv, "integrate, ppi, function", "download step (UniProt)", True, False),
        ("funRiceGenes genes", args.fun_genes, "integrate", "your copy, or download step (funRiceGenes)", True, False),
        ("funRiceGenes families", args.fun_families, "integrate", "your copy, or download step", True, False),
        ("funRiceGenes keywords", args.fun_keywords, "integrate, labels", "your copy, or download step", True, False),
        ("funRiceGenes papers", args.fun_references, "integrate, labels",
         "download step (paper years, for the time-split test)", True, False),
        ("gene BED", args.bed, "embed, train, report", "bed step", True, True),
        ("gene lengths", args.gene_lengths, "train (TPM)", "bed step", True, False),
        ("OGR embeddings", args.emb_dir, "train, function", "embed step (GPU)", True, True),
        ("JASPAR plant motifs", args.jaspar, "motifs", "download step (JASPAR 2026)", True, False),
        ("STRING links", args.string_links, "ppi", f"download step (STRING {STRING_VERSION}, rice, 'detailed')",
         True, False),
        ("STRING names", args.string_aliases, "ppi", f"download step (STRING {STRING_VERSION}, rice)", True, False),
        ("rice TF motifs", args.tf_motifs or "(none found)", "motifs",
         "optional: PlantTFDB Osj_TF_binding_motifs.meme.gz", False, False),
        ("rice TF motif table", args.tf_motif_info or "(none found)", "motifs",
         "optional: PlantTFDB Osj_TF_binding_motifs_information.txt", False, False),
        ("function categories", args.categories, "labels", "labels step writes the defaults; edit them", True, False),
        ("sample conditions", args.conditions, "coexp", "coexp step writes how it read the sheet; edit it", True, False),
        ("protein sequences", args.proteins, "blast, protein-embed", "proteins step (from GFF3 + genome)", True, False),
        ("RAP-DB annotation", args.rap_annotation or "(none found)", "blast, cards",
         "optional: rapdb.dna.naro.go.jp > Download > IRGSP-1.0_representative_<date>.tar.gz", False, False),
        ("MSU GO slim", args.go_slim or "(none found)", "function, cards",
         "optional: rice.uga.edu > Downloads > all.GOSlim_assignment (osa1_r7.all_models.GOSlim.txt)", False, False),
        ("RAP-DB proteins", args.rap_proteins or "(none found)", "blast",
         "optional: rapdb.dna.naro.go.jp > Download > IRGSP-1.0_protein_<date>.fasta.gz", False, False),
        ("STRING sequences", args.string_sequences, "blast", f"download step (STRING {STRING_VERSION}, rice)", True,
         False),
        ("expression atlas", args.atlas.split(",")[0], "coexp", "optional: public genes x samples table", False, False),
        ("protein model", args.esm_model if Path(args.esm_model).exists() or "/" not in args.esm_model
         else f"{args.esm_model} (Hugging Face)", "protein-embed",
         "downloads itself the first time (about 2.5 GB)", True, False),
    ]
    missing = []
    pw = min(48, max(len(str(row[1])) for row in inputs))
    uw = max(len(row[2]) for row in inputs)
    print(f"\n  {'status':10s} {'file':24s} {'path':{pw}s} {'used by':{uw}s} where it comes from")
    for label, path, used, source, made, required in inputs:
        if Path(path).exists():
            status = "ok"
        elif made:
            status = "to make"
        else:
            status = "MISSING" if required else "optional"
            if required:
                missing.append(f"{label} ({path})")
        print(f"  {status:10s} {label:24s} {str(path):{pw}s} {used:{uw}s} {source}")

    if os.getcwd() not in sys.path:
        sys.path.append(os.getcwd())
    packages = [("pandas", "all steps", "pandas"), ("numpy", "all steps", "numpy"),
                ("requests", "download", "requests"), ("openpyxl", "train, coexp (.xlsx sheets)", "openpyxl"),
                ("sklearn", "train, function", "scikit-learn"), ("torch", "embed, protein-embed", "torch"),
                ("transformers", "embed, protein-embed", "transformers")]
    print(f"\n  {'status':10s} {'package':24s} {'used by':22s}")
    for module, used, install in packages:
        try:
            found = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            found = False
        print(f"  {'ok' if found else 'MISSING':10s} {module:24s} {used:22s}"
              + ("" if found else f" install: {install}"))
        if not found and module not in ("torch", "transformers"):
            missing.append(f"package {install}")
    found = [n for n in ("diamond", "blastp") if shutil.which(n)]
    print(f"  {'ok' if found else 'optional':10s} {'protein search':24s} {'blast':22s} "
          + (", ".join(f"{n}: {shutil.which(n)}" for n in found) if found else
             "DIAMOND or BLAST+ not found: conda install -n rice -c bioconda -c conda-forge diamond"))
    # local language model: optional, for llm-labels and the card summaries
    base = args.ollama_url.rstrip("/")
    try:
        import requests
        resp = requests.get(f"{base}/api/tags", timeout=3)
        resp.raise_for_status()
        installed = [str(m.get("name", "")) for m in resp.json().get("models", []) or [] if m.get("name")]
        if args.llm_model and args.llm_model != "auto" and args.llm_model not in installed \
                and f"{args.llm_model}:latest" not in installed:
            status, text = "MISSING", f"Ollama at {base} has no {args.llm_model} (ollama pull {args.llm_model})"
        else:
            status, text = ("ok" if installed else "optional"), (
                f"Ollama at {base}: " + (", ".join(installed[:6]) if installed else "no models (ollama pull qwen2.5:7b)"))
    except Exception as exc:   # requests missing, refused, timeout, not JSON
        status, text = "optional", (f"Ollama not reachable at {base} ({type(exc).__name__}); only needed for "
                                    "llm-labels and card summaries")
    print(f"  {status:10s} {'Ollama':24s} {'llm-labels, cards':22s} {text}")
    mem = _proc_memory()
    if mem.get("total"):
        low = mem["total"] < 20e9
        print(f"  {'low' if low else 'ok':10s} {'memory':24s} {'function, coexp':22s} "
              f"{_gb(mem['total'])} for this Linux (WSL), {_gb(mem.get('available'))} free now"
              + ("; the function step can need 10+ GB: WSL takes half the PC's memory unless told otherwise. "
                 "To give it more, put '[wsl2]' and 'memory=24GB' on two lines in C:\\Users\\<you>\\.wslconfig, "
                 "run `wsl --shutdown` in Windows PowerShell and open Ubuntu again" if low else ""))
    print()
    if missing:
        log("check", "needed before `all` can finish: " + "; ".join(missing))
    else:
        log("check", "everything needed is present or will be made by the pipeline "
                     "(torch, transformers and the OGR model are needed only where the embed and protein-embed "
                     "steps run)")


# --------------------------------------------------------------------------------------------
# export: the full lists behind every summary table, for your own (meta-)analysis
# --------------------------------------------------------------------------------------------
#
# The summary tables keep the top of each list (50 candidates per category, a module's 5 hubs, the
# 20,000 clearest tissue-specific pairs, ...). `export` writes the complete lists from the run's own
# files into OUT_DIR/full/ and changes nothing else, so it can be run at any time, also while another
# run is going. Big lists are gzipped tab-separated files: R read.delim("x.tsv.gz"), Python
# pandas.read_csv("x.tsv.gz", sep="\t"). OUT_DIR/full/README.csv says what each file holds.

EXPORT_FILES = {   # file in OUT_DIR/full -> what it holds (also the README)
    "function_scores.tsv.gz": "every gene x every modelled category: score, precision measured in testing at that "
                              "score, the gene's label for it, rank among the unstudied genes, confident call or not",
    "function_calls.csv": "every confident call (not only the 3 best per gene), with its evidence",
    "function_precision_curves.csv": "per category: precision among the studied genes scoring at least a given score "
                                     "(cross-validated), the curve every precision in the tables comes from",
    "function_motif_enrichment.csv": "per category x promoter motif: known genes vs other studied genes with a site, "
                                     "odds ratio, p, FDR",
    "coexpression_edges.tsv.gz": "every co-expression link kept: all samples and each tissue, gene, partner, rank, r",
    "coexpression_module_members.csv": "every gene of every module (per tissue), its kME, studied or not, known "
                                       "functions",
    "coexpression_module_function_tests.csv": "every module x category test: known members, fold, p, FDR",
    "coexpression_regulator_tests.csv": "every module x transcription factor test: members with the TF's sites, "
                                        "fold, p, FDR, how well the TF follows the module here and in the other tissues",
    "differential_coexpression_all.tsv.gz": "every gene pair strong in one tissue and weak in another (thresholds "
                                            "--diff-min-r / --diff-max-r), with r in each tissue",
    "differential_coexpression_regulators.tsv.gz": "for the listed tissue-specific pairs: every TF that could explain "
                                                   "the difference (not only the best 3)",
    "promoter_tf_sites.tsv.gz": "strong binding sites of the rice TFs (PlantTFDB) in each promoter, near the TSS and "
                                "in the whole window",
    "protein_hits.tsv.gz": "every protein search hit (MSU proteins against MSU, RAP-DB and STRING): identity, "
                           "coverage of both, e-value, bitscore",
    "string_gene_links.tsv.gz": "every STRING link used, on MSU loci (score without text-mining and database "
                                "evidence)",
    "expression_by_tissue_and_condition.tsv.gz": "every gene: mean expression per tissue and change under each "
                                                 "condition of the sheet (treated minus its own batch's controls)",
    "kegg_neighbourhood_tests.tsv.gz": "every gene x KEGG pathway test among its neighbours (STRING partners and "
                                       "co-expressed genes), any p (the cards keep p <= 0.01)",
}


def _tsv_gz(df: pd.DataFrame, path) -> None:
    tmp = Path(str(path) + ".part")
    df.to_csv(tmp, sep="\t", index=False, compression="gzip")
    os.replace(tmp, path)


def _function_full_from_step(args, inp, names, scores, precision, labels_of, curves, is_te, symbols, evidence) -> None:
    """The function step's full lists, from its exact numbers (export rebuilds them only for older runs)."""
    full = Path(args.out_dir) / "full"
    full.mkdir(parents=True, exist_ok=True)
    rows, curve_rows = [], []
    rank_of = {}
    for c in names:
        y, s, prec = labels_of[c], scores[c], precision[c]
        pool = np.isnan(y) & ~is_te
        rank = np.full(inp.n, np.nan)
        order = np.flatnonzero(pool)[np.argsort(-s[pool], kind="stable")]
        rank[order] = np.arange(1, len(order) + 1)
        rank_of[c] = rank
        rows.append(pd.DataFrame({
            "MSU_ID": inp.genes, "Symbol": [symbols.get(g, "") for g in inp.genes], "Category": c,
            "Score": np.round(s, 6), "Precision_in_testing": np.round(prec, 3),
            "Label": np.where(y == 1, "known for it", np.where(y == 0, "studied, not for it", "not studied")),
            "Rank_among_unstudied": rank,
            "Confident_call": np.where((prec >= args.call_precision) & (y != 1) & ~is_te, "yes", "no")}))
        s_sorted, p_curve = curves[c]
        k = np.unique(np.linspace(0, len(s_sorted) - 1, min(len(s_sorted), 200)).round().astype(int))
        curve_rows.append(pd.DataFrame({"Category": c, "Score_at_least": np.round(s_sorted[k], 6),
                                        "Studied_genes_at_or_above": k + 1,
                                        "Known_at_or_above": np.round(p_curve[k] * (k + 1)).astype(int),
                                        "Precision": np.round(p_curve[k], 3)}))
    if rows:
        _tsv_gz(pd.concat(rows, ignore_index=True), full / "function_scores.tsv.gz")
        save_csv(pd.concat(curve_rows, ignore_index=True), full / "function_precision_curves.csv")
    cl = pd.DataFrame(evidence, columns=["MSU_ID", "Category", "Kind", "Score", "Precision_in_testing", "Evidence"])
    cl.insert(1, "Symbol", [symbols.get(g, "") for g in cl["MSU_ID"]])
    cl.insert(6, "Rank_among_unstudied", [rank_of[c][inp.index[g]] for g, c in zip(cl["MSU_ID"], cl["Category"])])
    save_csv(cl.sort_values(["Category", "Precision_in_testing", "Score"], ascending=[True, False, False]),
             full / "function_calls.csv")
    pr = Path(args.out_dir) / "function_predictions.csv"
    (full / "function_full.json").write_text(json.dumps({"written_by": "function step", "version": __version__,
                                                         "predictions_bytes": pr.stat().st_size}), encoding="utf-8")


def _function_full_lists(args, full: Path, notes: dict) -> None:
    out = Path(args.out_dir)
    pred, labels = _read_out(out / "function_predictions.csv"), _read_out(out / "function_labels.csv")
    if pred is None or labels is None:
        notes["function"] = "no function step output yet"
        return
    made = [full / f for f in ("function_scores.tsv.gz", "function_precision_curves.csv", "function_calls.csv")]
    try:
        stamp = json.loads((full / "function_full.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stamp = {}
    pr_now = (out / "function_predictions.csv").stat()
    if all(f.exists() and f.stat().st_mtime >= pr_now.st_mtime for f in made) \
            and stamp.get("predictions_bytes") == pr_now.st_size:
        notes["function"] = "scores, precision curves and calls as the function step wrote them"
        _motif_full(args, full, labels.set_index("MSU_ID"),
                    [c for c in pred.columns if c in labels.columns])
        return
    cats = [c for c in pred.columns if c in labels.columns]
    lab = labels.set_index("MSU_ID")
    studied = pred["MSU_ID"].isin(lab.index).to_numpy()
    te = pred["Status"].str.contains("TE-related", regex=False).to_numpy()
    rows, curves, calls = [], [], []
    evidence = _read_out(out / "function_evidence.csv")
    ev = {(g, c): e for g, c, e in zip(evidence["MSU_ID"], evidence["Category"], evidence["Evidence"])} \
        if evidence is not None else {}
    for c in cats:
        s = pd.to_numeric(pred[c], errors="coerce").to_numpy()
        y = np.full(len(pred), np.nan)
        known = pred["MSU_ID"].map(lab[c]).to_numpy() if c in lab.columns else np.full(len(pred), None)
        has = np.array([k not in (None, "") and not (isinstance(k, float) and np.isnan(k)) for k in known])
        y[has] = pd.to_numeric(pd.Series(known[has]), errors="coerce").to_numpy()
        ok = ~np.isnan(y) & np.isfinite(s)
        if ok.sum() < 2:
            continue
        curve = _precision_curve(y[ok], s[ok])
        prec = _est_precision(np.nan_to_num(s, nan=-1.0), curve)
        pool = np.isnan(y) & ~te & np.isfinite(s)
        rank = np.full(len(pred), np.nan)
        order = np.flatnonzero(pool)[np.argsort(-s[pool], kind="stable")]
        rank[order] = np.arange(1, len(order) + 1)
        label = np.where(y == 1, "known for it", np.where(y == 0, "studied, not for it", "not studied"))
        confident = (prec >= args.call_precision) & (y != 1) & ~te & np.isfinite(s)
        rows.append(pd.DataFrame({"MSU_ID": pred["MSU_ID"], "Symbol": pred["Symbol"], "Category": c,
                                  "Score": s, "Precision_in_testing": np.round(prec, 3), "Label": label,
                                  "Rank_among_unstudied": rank, "Confident_call": np.where(confident, "yes", "no")}))
        s_sorted, p_curve = curve
        k = np.unique(np.linspace(0, len(s_sorted) - 1, min(len(s_sorted), 200)).round().astype(int))
        curves.append(pd.DataFrame({"Category": c, "Score_at_least": np.round(s_sorted[k], 4),
                                    "Studied_genes_at_or_above": k + 1,
                                    "Known_at_or_above": np.round(p_curve[k] * (k + 1)).astype(int),
                                    "Precision": np.round(p_curve[k], 3)}))
        for i in np.flatnonzero(confident):
            g = pred.at[i, "MSU_ID"]
            calls.append({"MSU_ID": g, "Symbol": pred.at[i, "Symbol"], "Category": c,
                          "Kind": "additional (gene already studied for something else)" if studied[i] else "prediction",
                          "Score": round(float(s[i]), 4), "Precision_in_testing": round(float(prec[i]), 3),
                          "Rank_among_unstudied": "" if np.isnan(rank[i]) else int(rank[i]),
                          "Evidence": ev.get((g, c), "")})
    if calls and getattr(args, "export_evidence", False) and any(not c_["Evidence"] for c_ in calls) \
            and Path(args.bed).exists():
        # calls made by a run that listed evidence for the 3 best calls per gene only: worked out again
        log("export", "working out the evidence of every confident call (--export-evidence): reading the data")
        genes = read_bed(args.bed).drop_duplicates("Gene_ID")["Gene_ID"].tolist()
        with redirect_stdout(io.StringIO()):
            inp = load_function_inputs(args, genes)
        li = np.array([inp.index[g] for g in lab.index if g in inp.index])
        lab_in = lab.loc[[g for g in lab.index if g in inp.index]]
        sym_ = {g: s_.split(";")[0].strip() for g, s_ in zip(pred["MSU_ID"], pred["Symbol"]) if s_}

        def symbol(i):
            return sym_.get(inp.genes[i]) or inp.genes[i]

        by_cat = defaultdict(list)
        for k_, c_ in enumerate(calls):
            if not c_["Evidence"] and c_["MSU_ID"] in inp.index:
                by_cat[c_["Category"]].append(k_)
        prog = Progress("export", sum(len(v) for v in by_cat.values()), "calls explained", every=60)
        done_ = 0
        for c, ks in by_cat.items():
            y = np.full(inp.n, np.nan)
            y[li] = pd.to_numeric(lab_in[c], errors="coerce").to_numpy()
            known_idx = np.flatnonzero(~np.isnan(y))
            enrich = _motif_enrichment(inp.motif_counts, y, known_idx) if inp.motif_counts is not None else {}
            for k_ in ks:
                calls[k_]["Evidence"] = _evidence(inp, inp.index[calls[k_]["MSU_ID"]], y, c, enrich, symbol)
                done_ += 1
                prog.update(done=done_)
    if rows:
        _tsv_gz(pd.concat(rows, ignore_index=True), full / "function_scores.tsv.gz")
        save_csv(pd.concat(curves, ignore_index=True), full / "function_precision_curves.csv")
        cl = pd.DataFrame(calls, columns=["MSU_ID", "Symbol", "Category", "Kind", "Score", "Precision_in_testing",
                                          "Rank_among_unstudied", "Evidence"])
        save_csv(cl.sort_values(["Category", "Precision_in_testing", "Score"], ascending=[True, False, False]),
                 full / "function_calls.csv")
        missing = int((cl["Evidence"] == "").sum())
        notes["function"] = (f"{len(cats)} categories x {len(pred):,} genes scored; {len(cl):,} confident calls"
                             + (f" ({missing:,} without evidence text: the run that made them listed evidence for the "
                                "3 best calls per gene only; --export-evidence works it out)" if missing else ""))
    if rows:
        _motif_full(args, full, lab, cats)


def _motif_full(args, full: Path, lab: pd.DataFrame, cats) -> None:
    """Motif enrichment per category: the full table behind the motif evidence."""
    mh = Path(args.features_dir) / "motif_hits.npz"
    if mh.exists():
        from scipy.stats import hypergeom
        with np.load(mh, allow_pickle=False) as z:
            ids = [str(x) for x in z["gene_ids"]]
            key = "counts_near" if "counts_near" in z.files else "counts"
            has_site = z[key] > 0
            m_ids, m_names = [str(x) for x in z["motif_ids"]], [str(x) for x in z["motif_names"]]
            src = [str(x) for x in z["motif_source"]] if "motif_source" in z.files else [""] * len(m_ids)
        where = "near the TSS" if key == "counts_near" else "in the promoter"
        row_of = {g: i for i, g in enumerate(ids)}
        enr = []
        for c in cats:
            if c not in lab.columns:
                continue
            gs = [g for g in lab.index if g in row_of]
            yy = pd.to_numeric(lab.loc[gs, c], errors="coerce").to_numpy() == 1
            H = has_site[[row_of[g] for g in gs]]
            a, n1 = H[yy].sum(axis=0), int(yy.sum())
            cc, n0 = H[~yy].sum(axis=0), int((~yy).sum())
            if n1 < 5 or n0 < 5:
                continue
            odds = ((a + 0.5) / (n1 - a + 0.5)) / ((cc + 0.5) / (n0 - cc + 0.5))
            p = hypergeom.sf(a - 1, n1 + n0, a + cc, n1)
            enr.append(pd.DataFrame({"Category": c, "Motif_ID": m_ids, "Motif": m_names, "Source": src,
                                     f"Known_with_site_{where.replace(' ', '_')}": a, "Known_genes": n1,
                                     "Other_studied_with_site": cc, "Other_studied_genes": n0,
                                     "Odds_ratio": np.round(odds, 3), "P": p}))
        if enr:
            t = pd.concat(enr, ignore_index=True)
            t["FDR"] = _bh(t["P"].to_numpy())
            save_csv(t.sort_values(["Category", "P"]), full / "function_motif_enrichment.csv")


def _coexp_full_lists(args, full: Path, notes: dict) -> None:
    feat, out = Path(args.features_dir), Path(args.out_dir)
    cx = feat / "coexp.npz"
    if not cx.exists():
        notes["coexp"] = "no coexp step output yet"
        return
    parts = []
    with np.load(cx, allow_pickle=False) as z:
        ids = np.array([str(x) for x in z["gene_ids"]])
        conditions = [str(x) for x in z["conditions"]]
        nb, r = z["neighbours"], z["correlation"].astype(np.float32)
    ok = nb >= 0
    g_i, k_i = np.nonzero(ok)
    parts.append(pd.DataFrame({"Network": "all samples", "Gene": ids[g_i], "Partner": ids[nb[ok]],
                               "Rank": k_i + 1, "r": np.round(r[ok], 3)}))
    ct = feat / "coexp_tissues.npz"
    nets = {}
    if ct.exists():
        with np.load(ct, allow_pickle=False) as z:
            t_ids = np.array([str(x) for x in z["gene_ids"]])
            for ti, t in enumerate(str(x) for x in z["tissues"]):
                nbt, rt = z[f"neighbours_{ti}"], z[f"correlation_{ti}"].astype(np.float32)
                nets[t] = (nbt, rt, z[f"module_{ti}"], z[f"kme_{ti}"].astype(np.float32), z[f"expressed_{ti}"],
                           int(z[f"df_{ti}"]))
                okt = nbt >= 0
                gt, kt = np.nonzero(okt)
                parts.append(pd.DataFrame({"Network": t, "Gene": t_ids[gt], "Partner": t_ids[nbt[okt]],
                                           "Rank": kt + 1, "r": np.round(rt[okt], 3)}))
    edges = pd.concat(parts, ignore_index=True)
    _tsv_gz(edges, full / "coexpression_edges.tsv.gz")
    notes["coexp"] = f"{len(edges):,} co-expression links in {len(parts)} networks"
    if not nets:
        return
    # the tissue profiles again (the same columns and batches as the coexp step), modules as it found them
    if not (Path(args.expression).exists() and args.metadata and Path(args.metadata).exists()):
        notes["coexp"] += "; per-tissue lists need the expression table and the sheet"
        return
    genes = read_bed(args.bed).drop_duplicates("Gene_ID")["Gene_ID"].tolist() if Path(args.bed).exists() else list(t_ids)
    rap_msu = load_rap_msu(args.rap_msu) if Path(args.rap_msu).exists() else None
    with redirect_stdout(io.StringIO()):
        df, info = load_expression(args.expression, args.metadata, args.expr_transform, id_kind(genes), rap_msu,
                                   read_gene_lengths(args.gene_lengths), step="export")
    id_of = dict(zip(df.columns, info["experiment_ids"]))       # column names -> experiment IDs
    cols = [c for c in conditions if c in id_of]                # the coexp step's columns (duplicates left out)
    own_ids = [id_of[c] for c in cols]
    X = df.reindex(list(t_ids))[cols].to_numpy(dtype=np.float32)
    meta = read_metadata(args.metadata)
    units = sample_groups(meta, own_ids)
    tissue_of, batch_of = {}, {}
    for u in units.to_dict("records"):
        for e in u["samples"]:
            tissue_of[e], batch_of[e] = (u["Tissue"] or ""), u["Batch"]
    prof = tissue_profiles(np.nan_to_num(X), own_ids, tissue_of, batch_of, 1)
    tissues = [t for t in nets if t in prof]
    Z, ex, means, dfs, labs, kmes, eigs, nets2 = {}, {}, {}, {}, {}, {}, {}, {}
    for t in tissues:
        used, C, raw, _ = prof[t]
        nbt, rt, lab, kme, e_t, df_t = nets[t]
        Zt = np.zeros(C.shape, dtype=np.float32)
        idx = np.flatnonzero(e_t)
        Zt[idx] = _unit_rows(C[idx])
        Z[t], ex[t], means[t], dfs[t], labs[t], kmes[t] = Zt, e_t, raw.mean(axis=1), df_t, lab, kme
        E, _ = module_eigengenes(Zt[idx], lab[idx])
        eigs[t], nets2[t] = E, (nbt, rt)
    with redirect_stdout(io.StringIO()):
        analyse_tissue_modules(args, list(t_ids), tissues, Z, ex, means, dfs, nets2, labs, kmes, eigs,
                               summary=False, full_dir=full)
    notes["coexp"] += f"; modules, regulator tests and tissue-specific pairs of {', '.join(tissues)}"


def _other_full_lists(args, full: Path, notes: dict) -> None:
    feat, out = Path(args.features_dir), Path(args.out_dir)
    sym = _symbol_lookup(out)
    mh = feat / "motif_hits.npz"
    if mh.exists():
        with np.load(mh, allow_pickle=False) as z:
            ids = np.array([str(x) for x in z["gene_ids"]])
            tfg = [str(s) for s in z["motif_tf_genes"]] if "motif_tf_genes" in z.files else []
            m_ids = [str(x) for x in z["motif_ids"]]
            fam = dict(zip((str(g) for g in z["tf_family_genes"]), (str(f) for f in z["tf_family_names"]))) \
                if "tf_family_genes" in z.files else {}
            cols = [m for m, gs in enumerate(tfg) if gs]
            tabs = []
            if cols:
                S = z["counts_strong"][:, cols]
                Sn = z["counts_strong_near"][:, cols] if "counts_strong_near" in z.files else None
                A = z["counts"][:, cols]
                for j, m in enumerate(cols):
                    rows_ = np.flatnonzero(S[:, j] > 0)
                    if not len(rows_):
                        continue
                    for tf in tfg[m].split(";"):
                        tabs.append(pd.DataFrame({
                            "Gene": ids[rows_], "TF_gene": tf, "TF_symbol": sym.get(tf, ""), "TF_family": fam.get(tf, ""),
                            "Motif_ID": m_ids[m], "Strong_sites": S[rows_, j],
                            "Strong_sites_near_TSS": Sn[rows_, j] if Sn is not None else "",
                            "All_sites": A[rows_, j]}))
            if tabs:
                t = pd.concat(tabs, ignore_index=True)
                _tsv_gz(t, full / "promoter_tf_sites.tsv.gz")
                notes["motifs"] = f"{len(t):,} gene-TF pairs with strong sites"
    hits_p = feat / "blast" / "hits.tsv"
    if hits_p.exists():
        h = pd.read_csv(hits_p, sep="\t", header=None, names=_HIT_FIELDS, dtype={"qseqid": str, "sseqid": str})
        parts = h["sseqid"].str.split("__", n=1, expand=True)
        h.insert(1, "Target_set", parts[0])
        h.insert(2, "Target", parts[1] if parts.shape[1] > 1 else "")
        h = h.drop(columns=["sseqid"]).rename(columns={"qseqid": "MSU_ID"})
        h["Query_cover"] = (((h["qend"] - h["qstart"]).abs() + 1) / h["qlen"]).round(3)
        h["Target_cover"] = (((h["send"] - h["sstart"]).abs() + 1) / h["slen"]).round(3)
        h["Target_gene"] = [gene_level_id(t) if s_ in ("MSU", "RAP") else t for s_, t in zip(h["Target_set"], h["Target"])]
        h["Target_symbol"] = [sym.get(t, "") if s_ == "MSU" else "" for s_, t in zip(h["Target_set"], h["Target_gene"])]
        _tsv_gz(h, full / "protein_hits.tsv.gz")
        notes["blast"] = f"{len(h):,} protein hits"
    edges_p = feat / "ppi_edges.tsv.gz"
    if edges_p.exists():
        e = pd.read_csv(edges_p, sep="\t", dtype={"gene_a": str, "gene_b": str})
        e.insert(1, "symbol_a", [sym.get(g, "") for g in e["gene_a"]])
        e.insert(3, "symbol_b", [sym.get(g, "") for g in e["gene_b"]])
        _tsv_gz(e, full / "string_gene_links.tsv.gz")
        notes["ppi"] = f"{len(e):,} STRING gene links"


def _more_full_lists(args, full: Path, notes: dict) -> None:
    """Expression per tissue and condition for every gene, and every KEGG neighbourhood test (the cards
    step keeps only p <= 0.01)."""
    feat, out = Path(args.features_dir), Path(args.out_dir)
    cx = feat / "coexp.npz"
    if not cx.exists():
        return
    with np.load(cx, allow_pickle=False) as z:
        ids = [str(x) for x in z["gene_ids"]]
        nbr, r = z["neighbours"], z["correlation"].astype(np.float32)
        tn = [str(x) for x in z["tissue_names"]] if "tissue_names" in z.files else []
        T = z["tissue_means"].astype(np.float32) if tn else None
        rn = [str(x) for x in z["treatment_names"]] if "treatment_names" in z.files else []
        R = z["treatment_responses"].astype(np.float32) if rn else None
    sym = _symbol_lookup(out)
    if tn or rn:
        t = pd.DataFrame({"MSU_ID": ids, "Symbol": [sym.get(g, "") for g in ids]})
        for j, name in enumerate(tn):
            t[f"mean in {name}"] = np.round(T[:, j], 3)
        for j, name in enumerate(rn):
            t[f"change under {name}"] = np.round(R[:, j], 3)
        _tsv_gz(t, full / "expression_by_tissue_and_condition.tsv.gz")
        notes["expression"] = f"{len(tn)} tissues and {len(rn)} conditions for {len(ids):,} genes"
    kegg = _read_out(out / "kegg_pathways_by_gene.csv")
    if kegg is None or not len(kegg) or not Path(args.bed).exists():
        return
    genes = read_bed(args.bed).drop_duplicates("Gene_ID")["Gene_ID"].tolist()
    index = {g: i for i, g in enumerate(genes)}
    nb_lists = [set() for _ in genes]
    ep = feat / "ppi_edges.tsv.gz"
    if ep.exists():                     # the same neighbours as the cards step: STRING partners and
        e = pd.read_csv(ep, sep="\t", dtype={"gene_a": str, "gene_b": str})   # clearly co-expressed genes
        for a, b in zip(e["gene_a"], e["gene_b"]):
            if a in index and b in index:
                nb_lists[index[a]].add(index[b])
                nb_lists[index[b]].add(index[a])
    for i, g in enumerate(ids):
        if g in index:
            nb_lists[index[g]].update(index[ids[j]] for j, v in zip(nbr[i], r[i])
                                      if j >= 0 and v >= args.kegg_min_r and ids[j] in index)
    kegg = kegg[~kegg["Pathway_ID"].map(lambda p: bool(_GLOBAL_KEGG.match(p)))]
    names_k = dict(zip(kegg["Pathway_ID"], kegg["Pathway_name"]))
    member = defaultdict(set)
    for g, p in zip(kegg["MSU_ID"], kegg["Pathway_ID"]):
        if g in index:
            member[index[g]].add(p)
    indptr = np.concatenate([[0], np.cumsum([len(s_) for s_ in nb_lists])]).astype(np.int64)
    idx = np.array([j for s_ in nb_lists for j in sorted(s_)], dtype=np.int64)
    table = neighbourhood_kegg(len(genes), (indptr, idx), member, names_k, max_p=1.0)
    if len(table):
        table = table.assign(MSU_ID=[genes[i] for i in table["gene"]]).drop(columns="gene")
        _tsv_gz(table, full / "kegg_neighbourhood_tests.tsv.gz")
        notes["kegg"] = f"{len(table):,} gene-pathway neighbourhood tests"


def run_export(args) -> None:
    """Full lists of every analysis of this run (see EXPORT_FILES) into OUT_DIR/full/, plus a README."""
    out = Path(args.out_dir)
    full = out / "full"
    full.mkdir(parents=True, exist_ok=True)
    notes = {}
    if Path(out / "function_labels.csv").exists() and Path(out / "gene_keywords.csv").exists():
        with redirect_stdout(io.StringIO()):
            write_label_list(args)
    for part in (_function_full_lists, _coexp_full_lists, _other_full_lists, _more_full_lists):
        try:
            part(args, full, notes)
        except (OSError, ValueError, KeyError) as exc:
            notes[part.__name__] = f"not written: {type(exc).__name__}: {exc}"
    readme = []
    for folder in (out, full):
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.name.startswith(("run_status", ".")) or p.name.endswith(".part"):
                continue
            rows_n = cols_n = ""
            if p.suffix in (".csv", ".tsv") or p.name.endswith(".tsv.gz"):
                try:
                    sep = "," if p.suffix == ".csv" else "\t"
                    with (gzip.open(p, "rt", encoding="utf-8", errors="replace") if p.name.endswith(".gz")
                          else open(p, encoding="utf-8", errors="replace")) as fh:
                        head = fh.readline()
                        rows_n = sum(1 for _ in fh)
                    cols_n = len(next(csv.reader([head], delimiter=sep)))
                except OSError:
                    pass
            readme.append({"File": str(p.relative_to(out)), "Rows": rows_n, "Columns": cols_n,
                           "MB": round(p.stat().st_size / 1e6, 2),
                           "What it holds": EXPORT_FILES.get(p.name, "") if folder == full else
                           _OUTPUT_NOTES.get(p.name, "")})
    save_csv(pd.DataFrame(readme), full / "README.csv")
    for k, v in notes.items():
        log("export", f"{k}: {v}")
    log("export", f"full lists of every analysis -> {full}/ ({len([r for r in readme if r['File'].startswith('full')]):,} "
                  f"files; README.csv lists every output file with its size and what it holds)")


_OUTPUT_NOTES = {   # main output files, for the README written by export
    "rice_gene_master_table.csv": "one row per MSU locus: IDs, coordinates, names, KEGG, UniProt, funRiceGenes",
    "kegg_pathways_by_gene.csv": "gene-pathway pairs with pathway names",
    "uniprot_by_gene.csv": "UniProt entry -> MSU locus links, with how each link was made",
    "gene_keywords.csv": "literature keywords per gene, with paper title, year and evidence",
    "gene_papers.csv": "every gene-paper link (by keyword rows or gene symbol), with the abstract",
    "function_categories.csv": "categories, known genes per category, which ones were modelled",
    "function_labels.csv": "the studied genes and their categories (what the model learns from)",
    "llm_gene_labels.csv": "the language model's categories, quotes and one-sentence summary per studied gene",
    "label_agreement.csv": "per category: keyword patterns vs language model, counts and examples",
    "label_agreement_genes.csv": "every gene-category label with who found it, keywords and the model's quote",
    "function_validation.csv": "how well each category is predicted, per test and per data type",
    "function_predictions.csv": "a score per gene and category, the confident calls",
    "function_top_candidates.csv": "the best unstudied candidates per category, with the evidence",
    "function_evidence.csv": "the evidence behind the confident calls",
    "gene_function_cards.csv": "one card per gene",
    "gene_function_table.csv": "the cards in the 25-column layout",
    "protein_matches.csv": "per MSU protein: the same gene in RAP-DB and STRING, the closest relatives",
    "kegg_neighbourhood_predictions.csv": "pathways enriched among each gene's neighbours (p <= 0.01), with precision",
    "motif_summary.csv": "per motif: score cut-off and how many promoters have a site",
    "expression_condition_groups.csv": "tissues and conditions from the sheet, with the samples behind each",
    "coexpression_modules.csv": "per tissue: modules with hubs, known functions, candidate regulators",
    "gene_modules.csv": "per gene: module, kME and closest partners in each tissue",
    "differential_coexpression.csv": "the clearest tissue-specific gene pairs, with candidate regulators",
    "run_summary.json": "counts and settings from every step",
    "function_label_years.csv": "per gene and category: the year of the first paper (for the later-papers test)",
    "function_unmatched_keywords.csv": "literature keywords that fall in no category, with how often they occur",
    "funricegenes_by_gene.csv": "funRiceGenes per gene: symbols, family, keywords, papers",
    "id_map.csv": "MSU, RAP-DB and NCBI IDs per gene",
    "validation_metrics.csv": "expression model (train step): accuracy on held-out chromosomes",
    "unannotated_predictions.csv": "expression model: predicted expression of genes missing from your table",
    "measured_genes.txt": "genes with measured expression (train step)",
    "file_report.txt": "the inspect step's description of every input file",
    "stuck_where.txt": "where the code was when a step went silent for 20 minutes (run monitor)",
    "step_times.json": "how long each step took last time (for the ETA)",
}
EXPORT_FILES["function_full.json"] = "which step wrote the function lists (the export rebuilds them for older runs)"
EXPORT_FILES["README.csv"] = "this list"


# --------------------------------------------------------------------------------------------
# inspect: what every file in the project folder is (type, first lines, size), for checking inputs
# --------------------------------------------------------------------------------------------

_INSPECT_SIZE_ONLY = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".h5", ".pkl", ".pickle", ".joblib",
                      ".png", ".jpg", ".jpeg", ".gif", ".tif", ".tiff", ".pdf", ".mp4", ".bam", ".bai", ".sra", ".so",
                      ".exe", ".dll", ".parquet", ".feather", ".sqlite", ".sqlite3", ".db", ".msgpack", ".model",
                      ".dmnd", ".phr", ".pin", ".psq", ".pdb", ".pot", ".ptf", ".pto", ".pjs")
_INSPECT_SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", ".cache", "node_modules"}


def _human(n) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def _magic_type(path) -> str:
    with open(path, "rb") as fh:
        head = fh.read(8)
    for sig, kind in ((b"\x1f\x8b", "gzip"), (b"PK\x03\x04", "zip"), (b"PK\x05\x06", "zip"), (b"BZh", "bzip2"),
                      (b"\xfd7zXZ", "xz"), (b"\x93NUMPY", "npy"), (b"%PDF", "pdf"), (b"\x89PNG", "png"),
                      (b"\xff\xd8", "jpeg"), (b"SQLite format", "sqlite")):
        if head.startswith(sig):
            return kind
    if head.startswith(b"\x80") and str(path).endswith((".pkl", ".pickle", ".joblib", ".pt", ".pth")):
        return "pickle"
    try:
        if tarfile.is_tarfile(path):
            return "tar"
    except Exception:
        pass
    return "other"


def _looks_text(sample: bytes) -> bool:
    if not sample:
        return True
    if b"\x00" in sample:
        return False
    try:
        sample.decode("utf-8")
        return True
    except UnicodeDecodeError as exc:   # a multi-byte character cut at the end of the sample is fine
        if exc.start >= len(sample) - 4:
            return True
    text = sample.decode("latin-1")
    return sum(ch.isprintable() or ch in "\t\r\n" for ch in text) / len(text) > 0.95


def _count_stream(fh) -> tuple:
    """(lines, lines starting with '>', lines starting with 'MOTIF')"""
    n_lines, n_fasta, n_motif, tail = 0, 0, 0, b"\n"
    while True:
        block = fh.read(1 << 20)
        if not block:
            break
        joined = tail + block
        n_lines += block.count(b"\n")
        n_fasta += joined.count(b"\n>")
        n_motif += joined.count(b"\nMOTIF")
        tail = joined[-6:]
    if tail[-1:] not in (b"\n", b""):
        n_lines += 1
    return n_lines, n_fasta, n_motif


class _FileReport:
    HEAD_LINES, MAX_CHARS, MAX_DETAILED = 6, 220, 40
    COUNT_TEXT_LIMIT, COUNT_PACKED_LIMIT = 3e9, 80e6

    def __init__(self):
        self.lines = []

    def emit(self, text=""):
        print(text)
        self.lines.append(text)

    def short(self, line):
        line = line.rstrip("\r\n")
        return line if len(line) <= self.MAX_CHARS else line[:self.MAX_CHARS] + f" ...[{len(line)} chars]"

    def text(self, read_head, count_lines, name, indent="    "):
        raw = read_head()
        if not _looks_text(raw[:65536]):
            self.emit(f"{indent}binary content (not text); first bytes: {raw[:16]!r}")
            return
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
            self.emit(f"{indent}(not UTF-8: read as Latin-1)")
        lines = text.split("\n")
        if len(raw) >= 262144 and len(lines) > 1:
            lines = lines[:-1]                      # the last line may be cut
        nonblank = [ln for ln in lines if ln.strip()]
        first = nonblank[0] if nonblank else ""
        second = nonblank[1].strip() if len(nonblank) > 1 else ""
        is_fasta = first.startswith(">") and bool(re.fullmatch(r"[A-Za-z*.\-]+", second))
        if is_fasta:   # the first headers (they show the ID style and whether names are in them) and one sequence line
            heads = [ln for ln in nonblank if ln.startswith(">")][:3]
            for ln in [heads[0], second] + heads[1:]:
                self.emit(f"{indent}| {self.short(ln)}")
        else:
            for ln in nonblank[:self.HEAD_LINES]:
                self.emit(f"{indent}| {self.short(ln)}")
        data_lines = [ln for ln in lines[:200] if ln.strip() and not ln.startswith(("#", ">"))]
        is_json = name.endswith((".json", ".jsonl")) or first.lstrip().startswith(("{", "["))
        if not is_fasta and data_lines and not is_json:
            seps = {"tab": "\t", "comma": ",", "space": " ", "semicolon": ";", "pipe": "|"}
            best, cols = None, 1
            for label, sep in seps.items():
                n, freq = Counter(len(ln.split(sep)) for ln in data_lines[:50]).most_common(1)[0]
                if n > 1 and freq >= 0.6 * min(50, len(data_lines)) and (best is None or n > cols):
                    best, cols = label, n
            if best:
                header = data_lines[0].split(seps[best])
                self.emit(f"{indent}table: {best}-separated, {cols} columns; first row: "
                          + self.short(" | ".join(h.strip() for h in header[:12])) + (" ..." if len(header) > 12 else ""))
        if is_json and name.endswith(".jsonl"):
            try:
                rec = json.loads(first)
                self.emit(f"{indent}JSONL first record keys: {list(rec)[:20] if isinstance(rec, dict) else type(rec).__name__}")
            except Exception:
                pass
        elif is_json and name.endswith(".json") and len(raw) < 262144:
            try:
                obj = json.loads(text)
                self.emit(f"{indent}JSON top level: {list(obj)[:25] if isinstance(obj, dict) else f'list of {len(obj)}'}")
            except Exception:
                pass
        counted = count_lines()
        if counted:
            n_lines, n_fasta, n_motif = counted
            if is_fasta:
                self.emit(f"{indent}FASTA: {n_fasta:,} sequences, {n_lines:,} lines")
            else:
                self.emit(f"{indent}{n_lines:,} line{'s' if n_lines != 1 else ''}"
                          + (f"; {n_motif:,} MOTIF entries" if n_motif else ""))
        elif counted is None:
            self.emit(f"{indent}(lines not counted: large file)")

    def file(self, path, rel):
        size = os.path.getsize(path)
        name = os.path.basename(path).lower()
        kind = _magic_type(path)
        if kind == "other":
            with open(path, "rb") as fh:
                kind = "text" if _looks_text(fh.read(65536)) else "binary"
        self.emit(f"  {rel}   [{_human(size)}, {kind}]")
        if size == 0:
            self.emit("    (empty file)")
            return
        if name.endswith(_INSPECT_SIZE_ONLY) or kind in ("pdf", "png", "jpeg", "pickle", "sqlite"):
            self.emit("    (contents not shown: model weights, image, pickle, database or search index)")
            return
        if kind == "npy":
            try:
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                self.emit(f"    NumPy array: shape {arr.shape}, dtype {arr.dtype}")
            except Exception as exc:
                self.emit(f"    NumPy array (could not read: {exc})")
            return
        if kind == "zip":
            with zipfile.ZipFile(path) as zf:
                infos = [i for i in zf.infolist() if not i.is_dir()]
                if name.endswith((".xlsx", ".xlsm")):
                    self.xlsx(path)
                    return
                if name.endswith(".npz"):
                    try:
                        with np.load(path, allow_pickle=False) as z:
                            for key in list(z.files)[:20]:
                                try:
                                    self.emit(f"    array {key}: shape {z[key].shape}, dtype {z[key].dtype}")
                                except ValueError:
                                    self.emit(f"    array {key}: Python objects (needs pickle; not opened)")
                    except Exception as exc:
                        self.emit(f"    npz (could not read: {exc})")
                    return
                members = [i.filename for i in infos]
                exts = Counter(os.path.splitext(m)[1].lower() or "(none)" for m in members)
                self.emit(f"    zip with {len(members):,} files ({', '.join(f'{e} x{n}' for e, n in exts.most_common(6))})")
                for m in members[:5]:
                    self.emit(f"      - {m}")
                first = next((i for i in infos if i.file_size > 0), None)
                if first is not None:
                    self.emit(f"    first lines of {first.filename}:")
                    with zf.open(first) as fh:
                        self.text(lambda: fh.read(262144), lambda: False, first.filename.lower(), indent="      ")
            return
        if kind == "tar" or (kind == "gzip" and name.endswith((".tar.gz", ".tgz"))):
            try:
                with tarfile.open(path, "r:*") as tf:
                    members = []
                    for i, m in enumerate(tf):
                        members.append(m)
                        if i >= 20000:
                            break
                    files = [m for m in members if m.isfile()]
                    exts = Counter(os.path.splitext(m.name)[1].lower() or "(none)" for m in files)
                    self.emit(f"    tar archive with {len(files):,} files"
                              + (" (stopped counting at 20,000)" if len(members) > 20000 else "")
                              + f" ({', '.join(f'{e} x{n}' for e, n in exts.most_common(6))})")
                    for m in files[:5]:
                        self.emit(f"      - {m.name}")
                    if files:
                        fh = tf.extractfile(files[0])
                        if fh is not None:
                            self.emit(f"    first lines of {files[0].name}:")
                            self.text(lambda: fh.read(262144), lambda: False, files[0].name.lower(), indent="      ")
                return
            except Exception as exc:
                self.emit(f"    looks like a tar archive but could not be listed: {exc}")
                if kind != "gzip":
                    return
        if kind in ("gzip", "bzip2", "xz"):
            import bz2
            import lzma
            opener = {"gzip": gzip.open, "bzip2": bz2.open, "xz": lzma.open}[kind]

            def head():
                with opener(path, "rb") as fh:
                    return fh.read(262144)

            def count():
                if size > self.COUNT_PACKED_LIMIT:
                    return None
                with opener(path, "rb") as fh:
                    return _count_stream(fh)
            try:
                self.text(head, count, name[:-3] if name.endswith(".gz") else name)
            except Exception as exc:
                self.emit(f"    could not unpack: {exc}")
            return

        def head():
            with open(path, "rb") as fh:
                return fh.read(262144)

        def count():
            if size > self.COUNT_TEXT_LIMIT:
                return None
            with open(path, "rb") as fh:
                return _count_stream(fh)
        self.text(head, count, name)

    def xlsx(self, path):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            for ws in wb.worksheets[:4]:
                self.emit(f"    sheet '{ws.title}' ({ws.max_row} rows x {ws.max_column} columns):")
                for r, row in enumerate(ws.iter_rows(values_only=True)):
                    if r >= self.HEAD_LINES:
                        break
                    self.emit("      | " + self.short(" | ".join("" if v is None else str(v) for v in row[:15])))
            wb.close()
        except Exception as exc:
            self.emit(f"    Excel file (could not read: {exc})")

    def environment(self):
        import platform
        self.emit(f"rice_pipeline {__version__}; python {sys.version.split()[0]} on {platform.platform()}")
        for module, label in (("numpy", "numpy"), ("pandas", "pandas"), ("sklearn", "scikit-learn"),
                              ("openpyxl", "openpyxl"), ("requests", "requests"), ("torch", "torch"),
                              ("transformers", "transformers"), ("flash_attn", "flash-attn")):
            try:
                if importlib.util.find_spec(module) is None:
                    self.emit(f"  {label:14s} not installed")
                    continue
                mod = importlib.import_module(module)
                extra = ""
                if module == "torch":
                    try:
                        extra = (f" (CUDA {mod.version.cuda}, GPU {mod.cuda.get_device_name(0)}, "
                                 f"{mod.cuda.get_device_properties(0).total_memory / 1024 ** 3:.0f} GB)"
                                 if mod.cuda.is_available() else " (no CUDA GPU visible)")
                    except Exception as exc:
                        extra = f" (GPU check failed: {exc})"
                self.emit(f"  {label:14s} {getattr(mod, '__version__', '?')}{extra}")
            except Exception as exc:
                self.emit(f"  {label:14s} installed but failed to import: {str(exc).splitlines()[0][:120]}")
        for prog in ("diamond", "blastp", "ollama"):
            self.emit(f"  {prog:14s} {shutil.which(prog) or 'not found'}")
        try:
            st = os.statvfs(".")
            self.emit(f"  free disk space here: {_human(st.f_bavail * st.f_frsize)}")
        except Exception:
            pass


def run_inspect(args) -> None:
    """Every file in the project folder and its subfolders: real type, size and first lines.
    Nothing is changed. The report is also saved as file_report.txt."""
    root = os.path.abspath(".")
    started = time.time()
    rep = _FileReport()
    rep.emit(f"FILE REPORT for {root}  ({time.strftime('%Y-%m-%d %H:%M')})")
    rep.environment()
    zone = 0
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _INSPECT_SKIP_DIRS)
        rel_folder = os.path.relpath(folder, root)
        zone += sum(f.endswith(":Zone.Identifier") for f in files)
        files = sorted(f for f in files if not f.endswith(":Zone.Identifier") and f != "file_report.txt")
        total = sum(os.path.getsize(os.path.join(folder, f)) for f in files if os.path.isfile(os.path.join(folder, f)))
        rep.emit("")
        rep.emit(f"=== folder {rel_folder if rel_folder != '.' else '(project folder)'}: {len(files)} files, "
                 f"{_human(total)}" + (f"; subfolders: {', '.join(dirs)}" if dirs else ""))
        bulky = [f for f in files if f.lower().endswith(_INSPECT_SIZE_ONLY)]
        if len(bulky) > 3:
            sizes = {f: os.path.getsize(os.path.join(folder, f)) for f in bulky if os.path.isfile(os.path.join(folder, f))}
            exts = Counter(os.path.splitext(f)[1].lower() for f in bulky)
            rep.emit(f"  {len(bulky)} weight/image/binary files ({_human(sum(sizes.values()))}): "
                     + ", ".join(f"{e} x{n}" for e, n in exts.most_common(6)))
            files = [f for f in files if f not in set(bulky)]
        for i, f in enumerate(files):
            path = os.path.join(folder, f)
            rel = os.path.relpath(path, root)
            if i >= rep.MAX_DETAILED and len(files) > rep.MAX_DETAILED + 2:
                rest = files[i:]
                exts = Counter(os.path.splitext(x)[1].lower() or "(none)" for x in rest)
                size = sum(os.path.getsize(os.path.join(folder, x)) for x in rest if os.path.isfile(os.path.join(folder, x)))
                rep.emit(f"  ... and {len(rest)} more files ({_human(size)}): "
                         + ", ".join(f"{e} x{n}" for e, n in exts.most_common(8)) + f"; e.g. {', '.join(rest[:4])}")
                break
            try:
                if os.path.islink(path):
                    rep.emit(f"  {rel} -> link to {os.readlink(path)}")
                    if not os.path.exists(path):
                        rep.emit("    (broken link)")
                        continue
                rep.file(path, rel)
            except PermissionError:
                rep.emit(f"  {rel}   (no permission to read)")
            except Exception as exc:
                rep.emit(f"  {rel}   (could not inspect: {type(exc).__name__}: {exc})")
    rep.emit("")
    if zone:
        rep.emit(f"note: {zone} ':Zone.Identifier' files skipped (Windows download markers, not data; safe to delete)")
    rep.emit(f"done in {time.time() - started:.0f} s")
    Path("file_report.txt").write_text("\n".join(rep.lines) + "\n", encoding="utf-8")
    print("\nsaved as file_report.txt")


# --------------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Rice gene pipeline: IDs, KEGG, UniProt, OGR expression prediction "
                                            "and gene function prediction in one script.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--version", action="version", version=f"rice_pipeline {__version__}")
    p.add_argument("--from", dest="from_step", choices=STEPS, default=None,
                   help="with 'all': start at this step (e.g. all --from coexp re-runs coexp and everything after it)")
    p.add_argument("step", choices=["all", "check", "inspect", "status"] + STEPS + ["label-list", "search", "selftest"],
                   help="step to run ('all' runs every step in order; 'check' lists missing files; "
                        "'search' finds genes by keyword; 'selftest' checks that OGR and ESM-2 load and run "
                        "on this machine)")
    p.add_argument("--query", help='search: words to look for, e.g. "blast resistance" or "blast|sheath blight"')
    g = p.add_argument_group("input files")
    g.add_argument("--locus-info", default="all.locus_brief_info.txt", help="MSU locus brief info")
    g.add_argument("--rap-msu", default="rap_msu.txt", help="RAP-DB RAP-MSU table")
    g.add_argument("--rap-ncbi", default=RAP_NCBI_DEFAULT,
                   help="RAP -> NCBI GeneID table; downloaded from Ensembl BioMart if missing "
                        "(a RAP-DB conversion file also works)")
    g.add_argument("--kegg-links", default="rice_kegg_pathways.txt", help="KEGG link/pathway/osa")
    g.add_argument("--kegg-names", default="kegg_pathway_names.txt", help="KEGG list/pathway/osa")
    g.add_argument("--uniprot-tsv", default="uniprot_rice.tsv", help="UniProt entries (download step)")
    g.add_argument("--gff", default="data/msu_rice.gff3", help="MSU GFF3 annotation")
    g.add_argument("--bed", default="data/rice_genes.bed", help="gene BED6 written by the bed step")
    g.add_argument("--gene-lengths", default="data/rice_gene_lengths.tsv",
                   help="exon lengths written by the bed step (for TPM)")
    g.add_argument("--genome", default="data/osa1_r7.asm.fa.gz", help="genome FASTA (.gz is fine)")
    g.add_argument("--expression", default="data/reads.csv", help="genes x experiments table")
    g.add_argument("--metadata", default="data/metadata.csv",
                   help="experiment sheet (.csv, .tsv or .xlsx) with 'Experiment ID' and 'Experiment name'; "
                        "'Tissue', 'Treatment' and 'Development stage' columns are used too when present")
    g.add_argument("--model-dir", default=DEFAULT_MODEL_DIR,
                   help=f"OGR model folder (hf download {OGR_HF_REPO} --local-dir {DEFAULT_MODEL_DIR})")
    g.add_argument("--fun-genes", default="geneInfo.table.txt",
                   help="funRiceGenes characterised genes (geneInfo_fun.txt is found too)")
    g.add_argument("--fun-families", default="famInfo.table.txt",
                   help="funRiceGenes gene families (genefam_fun.txt is found too)")
    g.add_argument("--fun-keywords", default="geneKeyword.table.txt",
                   help="funRiceGenes literature keywords (geneKeywordfun.txt is found too)")
    g.add_argument("--fun-references", default="reference.table.txt", help="funRiceGenes paper list")
    g.add_argument("--jaspar", default="data/jaspar_plants.txt",
                   help="transcription-factor motifs (JASPAR, MEME or TRANSFAC format, or a .zip of single "
                        "motif files); a JASPAR plants file already in the project is found; downloaded if missing")
    g.add_argument("--tf-motifs", default="auto",
                   help="rice TF motifs that name the TF gene binding them (PlantTFDB Osj_TF_binding_motifs.meme"
                        "[.gz]); auto = found in the project if there")
    g.add_argument("--tf-motif-info", default="auto",
                   help="PlantTFDB Osj_TF_binding_motifs_information.txt (TF families, matrix -> gene)")
    g.add_argument("--string-links", default=f"data/{STRING_TAXON}.{STRING_LINKS}.txt.gz",
                   help="STRING rice links with a score per evidence channel; downloaded if missing")
    g.add_argument("--string-aliases", default=f"data/{STRING_TAXON}.{STRING_ALIASES}.txt.gz",
                   help="STRING rice protein names and IDs; downloaded if missing")
    g.add_argument("--atlas", default=DEFAULT_ATLAS,
                   help="optional public expression table(s) for co-expression, genes x samples; "
                        "several: a.tsv,b.tsv")
    g.add_argument("--rap-annotation", default="auto",
                   help="RAP-DB annotation (IRGSP-1.0_representative_<date>.tar.gz, or its GFF files): names, "
                        "symbols, GO, positions of RAP genes for the output; auto = found in the project (rap_rice.gz)")
    g.add_argument("--go-slim", default="auto",
                   help="MSU GO slim (osa1_r7.all_models.GOSlim.txt): GO terms from Arabidopsis homologs, used by "
                        "the function model; auto = found in the project")
    g.add_argument("--rap-proteins", default="auto",
                   help="RAP-DB protein FASTA (IRGSP-1.0_protein_<date>.fasta.gz) for the blast step; auto = found in "
                        "the project")
    g.add_argument("--string-sequences", default=f"data/{STRING_TAXON}.protein.sequences.v{STRING_VERSION}.fa.gz",
                   help="STRING rice japonica protein sequences for the blast step; downloaded if missing")
    g.add_argument("--proteins", default="data/rice_proteins.faa",
                   help="protein FASTA; made by the proteins step if missing (MSU all.pep also works)")
    g.add_argument("--conditions", default="data/conditions.tsv",
                   help="how each sample group of the experiment sheet is read and what it is compared with; "
                        "written by the coexp step (rules, or the language model with --llm-model); edit to correct")
    g.add_argument("--categories", default="data/function_categories.tsv",
                   help="function categories (written with defaults by the labels step; edit to change)")
    g.add_argument("--esm-model", default=ESM_DEFAULT,
                   help="protein language model: a Hugging Face name (downloaded the first time) or a folder")
    o = p.add_argument_group("outputs")
    o.add_argument("--out-dir", default="output")
    o.add_argument("--emb-dir", default="ogr_embeddings",
                   help="embedding cache, kept outside OUT_DIR so clearing outputs never deletes it")
    o.add_argument("--features-dir", default="features",
                   help="motif counts, STRING links, co-expression and protein embeddings")
    d = p.add_argument_group("download")
    d.add_argument("--uniprot-query", default="(taxonomy_id:4530)",
                   help="all rice entries; the Reviewed column tells curated from unreviewed ones")
    d.add_argument("--uniprot-api", default="https://rest.uniprot.org")
    d.add_argument("--biomart-url", default="https://plants.ensembl.org/biomart/martservice")
    d.add_argument("--kegg-api", default="https://rest.kegg.jp")
    d.add_argument("--funrice-url", default=FUNRICE_URL, help="where funRiceGenes tables are downloaded from")
    d.add_argument("--jaspar-url", default=JASPAR_URL, help="JASPAR plant motif file to download")
    d.add_argument("--string-url", default=STRING_URL, help="STRING download server")
    e = p.add_argument_group("embed (OGR)")
    e.add_argument("--context-length", type=int, default=32768, help="window size in bp")
    e.add_argument("--window-center", choices=["tss", "gene"], default="tss",
                   help="centre windows on the TSS, or on the gene midpoint (the original script)")
    e.add_argument("--batch-size", type=int, default=2)
    e.add_argument("--device", default="auto", help="auto, cuda, cuda:1, cpu ...")
    e.add_argument("--attn", choices=["auto", "flash_attention_2", "sdpa", "eager"], default="auto",
                   help="attention kernel; auto = flash-attn if installed, else PyTorch's sdpa, else eager")
    e.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                   help="auto = bf16 on GPUs that support it, else fp32")
    e.add_argument("--skip-te", action="store_true", help="do not embed TE-related loci")
    e.add_argument("--force", action="store_true",
                   help="redo the step's cache from scratch (OGR or protein embeddings, motif counts)")
    t = p.add_argument_group("train")
    t.add_argument("--expr-transform", choices=["auto", "tpm-log1p", "cpm-log1p", "log1p", "none"],
                   default="auto", help="auto: counts -> tpm-log1p, TPM/FPKM -> log1p, log values -> none")
    t.add_argument("--val-chroms", default="Chr11,Chr12",
                   help="chromosomes held out to check predictions (11 and 12 share a duplicated "
                        "segment, so they are held out together)")
    t.add_argument("--predict-with", choices=["best", "ogr", "kmer"], default="best",
                   help="model used for the final predictions; best = the one that did better held out")
    t.add_argument("--hidden", type=int, default=256, help="hidden units in the expression head")
    t.add_argument("--alpha", type=float, default=1e-3, help="L2 regularisation of the head")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--max-epochs", type=int, default=200)
    t.add_argument("--seed", type=int, default=0)
    f = p.add_argument_group("function prediction")
    f.add_argument("--min-positives", type=int, default=25,
                   help="categories with fewer known genes are not modelled")
    f.add_argument("--export-evidence", action="store_true",
                   help="export: work out the evidence text of every confident call that has none (calls of an "
                        "earlier version, which explained the 3 best per gene only); reads all the data, minutes")
    f.add_argument("--llm-abstracts", choices=["missing", "all", "none"], default="missing",
                   help="llm-labels: paper abstracts (reference.table.txt) for studied genes without keywords "
                        "(missing), for every studied gene (all: re-reads all), or never (none)")
    f.add_argument("--label-source", choices=["auto", "patterns", "model", "both"], default="auto",
                   help="where the known functions come from: the keyword patterns of the categories file, "
                        "the language model's reading of the papers (llm-labels step), or both (a gene is a "
                        "known example when either finds the category); auto = both when llm-labels was run")
    f.add_argument("--motif-up", type=int, default=3000, help="promoter: bp before the TSS scanned for motifs")
    f.add_argument("--motif-down", type=int, default=200, help="promoter: bp after the TSS scanned for motifs")
    f.add_argument("--motif-near", type=int, default=1000,
                   help="promoter: sites this close before the TSS (and after it) are also counted apart from the "
                        "farther ones; most working sites sit within 1 kb, so far chance matches do not drown them")
    f.add_argument("--motif-pvalue", type=float, default=1e-4, help="a motif site must be this rare by chance")
    f.add_argument("--threads", type=int, default=0, help="CPU cores for motif scanning (0 = all)")
    f.add_argument("--chrom-window", type=int, default=100000,
                   help="function: genes within this many bp on the chromosome count as neighbours")
    f.add_argument("--blast-tool", choices=["auto", "diamond", "blastp"], default="auto",
                   help="protein search program for the blast step (auto: DIAMOND if installed, else NCBI blastp)")
    f.add_argument("--blast-path", default="", help="the diamond or blastp program, when it is not on the PATH")
    f.add_argument("--blast-max-targets", type=int, default=25, help="blast: matches kept per protein")
    f.add_argument("--esm-batch-tokens", type=int, default=8192,
                   help="protein-embed: amino acids per GPU batch (lower it if CUDA runs out of memory)")
    f.add_argument("--ppi-min-score", type=float, default=0.3,
                   help="lowest STRING score (0-1, recomputed without text-mining/database) kept")
    f.add_argument("--coexp-k", type=int, default=50, help="co-expressed neighbours kept per gene")
    f.add_argument("--tissue-min-samples", type=int, default=20,
                   help="coexp: a tissue with at least this many samples (in studies of 2+) gets its own network and "
                        "modules (0 = none)")
    f.add_argument("--module-resolution", type=float, default=1.0,
                   help="coexp: module size (higher = more, smaller modules)")
    f.add_argument("--module-min-size", type=int, default=10, help="coexp: smallest module kept")
    f.add_argument("--diff-min-r", type=float, default=0.7,
                   help="coexp: tissue-specific pairs: r at least this in one tissue ...")
    f.add_argument("--diff-max-r", type=float, default=0.3, help="coexp: ... and at most this in another")
    f.add_argument("--diff-pairs", type=int, default=20000, help="coexp: tissue-specific pairs listed")
    f.add_argument("--embedding-dims", type=int, default=32,
                   help="main axes kept from each embedding (OGR, ESM-2) for the function model")
    f.add_argument("--cv-folds", type=int, default=5, help="cross-validation folds")
    f.add_argument("--time-cutoff", default="auto",
                   help="year for the time-split test: learn from papers up to it, test on genes first "
                        "published later (auto = the year by which 70%% of genes were published; none = skip)")
    f.add_argument("--fn-trees", type=int, default=200, help="boosting rounds per model")
    f.add_argument("--fn-learning-rate", type=float, default=0.06)
    f.add_argument("--no-ablation", action="store_true",
                   help="skip the one-data-type-only comparison models (faster)")
    f.add_argument("--function-categories", default="",
                   help="model only these categories, comma-separated (default: all with enough known genes)")
    f.add_argument("--top-n", type=int, default=50, help="candidates listed per category")
    f.add_argument("--call-precision", type=float, default=0.5,
                   help="a gene gets a predicted function when genes scoring that high in testing were "
                        "known examples at least this often")
    c = p.add_argument_group("local language model (Ollama, optional): llm-labels and card summaries")
    c.add_argument("--llm-model", default="",
                   help="Ollama model that reads the papers' keywords (llm-labels), the experiment sheet's "
                        "groups the rules cannot read (coexp) and writes the short card summaries from the card's "
                        "facts only, e.g. qwen2.5:14b, llama3.1:8b, or auto (the first installed model); empty = none")
    c.add_argument("--ollama-url", default="http://localhost:11434", help="where Ollama is listening")
    c.add_argument("--llm-limit", type=int, default=0,
                   help="llm-labels: read only the first N genes (a trial run to check speed and quality; the "
                        "answers are kept, so the full run later does not repeat them); 0 = all")
    c.add_argument("--kegg-min-r", type=float, default=0.6,
                   help="pathways from neighbours: co-expressed genes count as neighbours from this correlation up")
    c.add_argument("--llm-genes", default="predicted",
                   help="which genes get a summary: predicted (with a prediction or a known function), all, "
                        "or a number N (the N most confident)")
    return p


DEFAULT_MODEL_DIR = "models/OneGenomeRice_model"
PATH_ALTERNATIVES = {  # argument: other names and places tried, in order, when the default is missing
    "locus_info": ["data/all.locus_brief_info.txt", "*locus_brief_info*", "data/*locus_brief_info*"],
    "rap_msu": ["data/rap_msu.txt", "RAP-MSU*.txt*", "data/RAP-MSU*.txt*"],
    "rap_ncbi": ["data/rap_ncbi_biomart.tsv", "rap_ncbi_conversion*.txt*", "data/rap_ncbi_conversion*.txt*",
                 "*ensembl_to_ncbi*.csv", "data/*ensembl_to_ncbi*.csv", "*ensembl_to_ncbi*.t*",
                 "data/*ensembl_to_ncbi*.t*", "mart_export*.txt", "data/mart_export*.txt"],
    "kegg_links": ["data/rice_kegg_pathways.txt"],
    "kegg_names": ["kegg_pathway_list.txt", "data/kegg_pathway_names.txt", "data/kegg_pathway_list.txt"],
    "uniprot_tsv": ["data/uniprot_rice.tsv"],
    "gff": ["msu_rice.gff3", "*all_models.gff3*", "data/*all_models.gff3*"],
    "genome": ["osa1_r7.asm.fa.gz", "data/osa1_r7.asm.fa", "osa1_r7.asm.fa"],
    "expression": ["reads.csv"],
    "metadata": ["data/metadata.xlsx", "data/metadata.tsv", "data/metadata.txt", "metadata.csv", "metadata.xlsx"],
    "jaspar": ["data/JASPAR*CORE*plants*", "JASPAR*CORE*plants*", "data/jaspar*plants*", "jaspar*plants*"],
    "string_links": [f"data/{STRING_TAXON}.protein.links.detailed.v*.txt*",
                     f"{STRING_TAXON}.protein.links.detailed.v*.txt*"],
    "string_aliases": [f"data/{STRING_TAXON}.protein.aliases.v*.txt*", f"{STRING_TAXON}.protein.aliases.v*.txt*"],
    "string_sequences": [f"data/{STRING_TAXON}.protein.sequences.v*.fa*", f"{STRING_TAXON}.protein.sequences.v*.fa*"],
}
AUTO_FILES = {  # arguments whose default is 'auto': used when found, otherwise left out
    "tf_motifs": ["data/*TF_binding_motifs.meme*", "*TF_binding_motifs.meme*"],
    "tf_motif_info": ["data/*TF_binding_motifs_information*", "*TF_binding_motifs_information*"],
    "rap_proteins": ["IRGSP-1.0_protein*.fa*", "data/IRGSP-1.0_protein*.fa*", "*IRGSP-1.0*pep*.fa*",
                     "data/*IRGSP-1.0*pep*.fa*"],
    "rap_annotation": ["IRGSP-1.0_representative*.tar.gz", "data/IRGSP-1.0_representative*.tar.gz", "rap_rice.gz",
                       "data/rap_rice.gz", "rap_rice", "data/rap_rice", "IRGSP-1.0_representative/locus.gff"],
    "go_slim": ["*all_models.GOSlim*", "data/*all_models.GOSlim*", "*GOSlim*.txt*", "data/*GOSlim*.txt*"],
}


def _year_in(name: str) -> int:
    years = [int(y) for y in re.findall(r"(?<!\d)(?:19|20)\d\d(?!\d)", name)]
    return max(years) if years else 0


def _find_file(candidates):
    """First existing file among names and glob patterns; for a pattern, the newest-looking match."""
    for cand in candidates:
        if any(ch in cand for ch in "*?["):
            hits = [p for p in Path(".").glob(cand) if p.is_file() and not p.name.endswith(":Zone.Identifier")]
            if hits:
                return str(sorted(hits, key=lambda p: (-_year_in(p.name), p.name))[0])
        elif Path(cand).is_file():
            return cand
    return None


def resolve_paths(args, parser) -> None:
    """Find inputs saved under other names or folders when the default path is missing, so files
    already in the project are used as they are. Paths given on the command line are never changed."""
    resolve_funrice_paths(args)
    notes = []
    args.auto_found = set()        # arguments set here, not on the command line
    for arg, candidates in PATH_ALTERNATIVES.items():
        path, default = getattr(args, arg), parser.get_default(arg)
        if path == default and not Path(path).exists():
            found = _find_file(candidates)
            if found:
                setattr(args, arg, found)
                args.auto_found.add(arg)
                notes.append(f"--{arg.replace('_', '-')} {found}")
    for arg, candidates in AUTO_FILES.items():
        if getattr(args, arg) == "auto":
            found = _find_file(candidates)
            setattr(args, arg, found or "")
            if found:
                notes.append(f"--{arg.replace('_', '-')} {found}")
    if args.model_dir == parser.get_default("model_dir") and not (Path(args.model_dir) / "config.json").exists():
        folders = [Path("models/ogr-1.25b")] + sorted(p.parent for p in Path("models").glob("*/config.json"))
        folders = [f for f in folders if (f / "config.json").exists()]
        named = [f for f in folders if re.search(r"onegenome|ogr", f.name, flags=re.I)]
        mixtral = [f for f in folders if "mixtral" in (f / "config.json").read_text(errors="replace").lower()]
        pick = (named or mixtral or [None])[0]
        if pick is not None:
            args.model_dir = str(pick)
            notes.append(f"--model-dir {pick}")
    if notes and args.step not in ("search",):
        log("paths", "found in the project: " + "; ".join(notes))


def resolve_funrice_paths(args) -> None:
    """Pick up funRiceGenes tables saved under other names or in data/ (e.g. geneInfo_fun.txt)."""
    for arg, (name, other_names) in FUNRICE_FILES.items():
        path = getattr(args, arg)
        if Path(path).exists() or path != name:  # found, or chosen explicitly
            continue
        for candidate in other_names + [f"data/{n}" for n in [name] + other_names]:
            if Path(candidate).exists():
                setattr(args, arg, candidate)
                break


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    resolve_paths(args, parser)
    if args.step == "check":
        run_check(args)
        return 0
    if args.step == "inspect":
        run_inspect(args)
        return 0
    if args.step == "status":
        run_status(args)
        return 0
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    runners = {"download": run_download, "integrate": run_integrate, "bed": run_bed,
               "embed": run_embed, "train": run_train, "llm-labels": run_llm_labels, "labels": run_labels,
               "motifs": run_motifs,
               "proteins": run_proteins, "blast": run_blast, "protein-embed": run_protein_embed, "ppi": run_ppi,
               "coexp": run_coexp, "function": run_function, "cards": run_cards, "report": run_report,
               "export": run_export,
               "search": run_search, "label-list": run_label_list,
               "selftest": run_selftest}
    steps = STEPS if args.step == "all" else [args.step]
    if args.from_step:
        if args.step != "all":
            print(f"ERROR: --from goes with the 'all' step: python rice_pipeline.py all --from {args.from_step} ...",
                  file=sys.stderr)
            return 2
        steps = STEPS[STEPS.index(args.from_step):]
    if args.step in ("search", "selftest", "label-list", "export"):   # run alone, these leave the status of a
        MONITOR.out_dir = None                                        # run that may be going alone
    else:
        MONITOR.begin(args.out_dir, steps, "python rice_pipeline.py " + " ".join(argv if argv is not None else sys.argv[1:]))
    step = None
    try:
        for step in steps:
            MONITOR.step_start(step)
            try:
                runners[step](args)
                MONITOR.step_end(step, "done")
                _free_memory()
            except MissingDependency as exc:
                MONITOR.step_end(step, "skipped", str(exc).splitlines()[0])
                if args.step != "all":
                    raise
                log(step, f"skipped: {exc}")
    except PipelineError as exc:
        if step is not None and MONITOR.state.get(step) == "running":
            MONITOR.step_end(step, "failed", str(exc).splitlines()[0])
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if step is not None and MONITOR.state.get(step) == "running":
            MONITOR.step_end(step, "stopped", "stopped with Ctrl+C")
        print("\nStopped. Running the same command again resumes the embed, protein-embed and llm-labels "
              "steps and the card summaries where they stopped.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
