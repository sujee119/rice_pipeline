# Rice gene function prediction

Predicts functions for the 55,986 rice (MSU7) gene loci from co-expression, protein, promoter,
network and DNA-embedding evidence.

**This repository holds the analysis code, its configuration files, and the figures, tables and
per-panel source data of the manuscript** (in `submission/`). The bulk generated data are archived
at Zenodo, and third-party inputs are linked below and must be downloaded from their original
sources.

## Manuscript figures, tables and source data

`submission/` holds what accompanies the paper:

| Path | Contents |
|---|---|
| `submission/main/` | the six manuscript figures as vector PDFs (Figs 2 and 4 run to two pages) |
| `submission/supplementary/figures_pdf/` | the 25 supplementary figures as vector PDFs, 45 files with page suffixes |
| `submission/supplementary/figures_tiff/` | the same figures as 600-dpi LZW TIFFs |
| `submission/supplementary/tables/` | Supplementary Tables S1-S8 as CSV |
| `submission/supplementary/source_data/` | 96 CSVs, one per figure panel, with `source_data_index.csv` mapping each to its figure and panel |

Figure and table numbering matches the manuscript. The manuscript itself is not in this
repository.

## Results

All generated data files are deposited at Zenodo under CC BY 4.0:

**https://doi.org/10.5281/zenodo.25706675**

The main result is the complete prediction table for all 55,986 loci — a best guess per locus with
a calibrated probability, its supporting evidence and a short summary:

| File | What it is |
|---|---|
| `final_predictions_all_genes.csv` | **complete predictions for all 55,986 loci** |
| `final_predictions_all_genes.xlsx` | the same table as a workbook |
| `final_calls.csv` | the confident calls only |
| `final_calibration.csv` | per-category calibration and reliability |
| `function_labels.csv` | the label set of characterized genes, by category |
| `function_categories.tsv` | the 77 function categories |
| `function_contribution.csv` | learning share of each evidence type, per category |
| `function_validation.csv` | accuracy of each category under the three tests |
| `expression_tpm.csv.gz` | gene × sample TPM matrix from the compendium |
| `sample_metadata.csv` | the RNA-seq samples, with accessions and QC outcome |
| `coexpression_modules.csv`, `gene_modules.csv.gz` | tissue co-expression modules |
| `rice_gene_master_table.csv.gz` | every gene with all computed evidence |

See `README.md` inside the deposit for the complete file list.

## Contents of this repository

| Path | What it is |
|---|---|
| `rice_pipeline.py`, `rice_ensemble.py`, `rice_layer2.py`, `rice_final.py`, `rice_contribution.py`, `rice_omics_check.py`, `rice_post_analysis.py`, `rice_source_data.py`, `rice_examples_excel.py`, `rice_clean.py` | pipeline stages |
| `rice_master.sh` | runs all stages |
| `setup_env.sh` | builds the conda environment |
| `resume_cpu.sh`, `safe_stop_1230.sh`, `inspect_files.py` | run helpers |
| `README_master.txt`, `README_v2.txt` | how to run, and what each stage writes |
| `data/` | configuration: sample sheet (`metadata.csv`), `conditions.tsv`, `function_categories.tsv` (with the dated copy of the previous version) and `layer2_rules.tsv` |
| `keywords.xlsx` | keyword rules used to read the literature |
| `figures/pipeline_diagram.svg` | overview of the pipeline |
| `gene_module_galaxy_map.html` | interactive map of the co-expression modules (download, then open in a browser) |
| `conditions_to_check.tsv`, `ricepilaf_intervals.txt` | the treatment conditions and the RicePilaf intervals used for comparison |
| `master_pipeline_args.txt`, `master_status.txt`, `master.log` | the arguments and log of the published run |

Running the pipeline writes `features/`, `output/` and `output_mix/`. Those directories are not in
this repository; the archived copies of what they contained are at the Zenodo DOI above.

## Data to download

File names and locations the pipeline expects are listed at the top of `rice_pipeline.py`.

| Source | Used for | Link |
|---|---|---|
| MSU Rice Genome Annotation Project, release 7 | genome, gene models, locus information, GO slim | https://rice.uga.edu/download_osa1r7.shtml |
| RAP-DB (IRGSP-1.0) | proteins, annotation, RAP-MSU ID table | https://rapdb.dna.naro.go.jp/download/irgsp1.html |
| funRiceGenes | characterized genes, families, keywords, papers | https://github.com/funRiceGenes/funRiceGenes.github.io |
| STRING 12.5, taxon 39947 | protein links | https://stringdb-downloads.org/download/protein.links.detailed.v12.5/39947.protein.links.detailed.v12.5.txt.gz |
| | aliases | https://stringdb-downloads.org/download/protein.aliases.v12.5/39947.protein.aliases.v12.5.txt.gz |
| | sequences | https://stringdb-downloads.org/download/protein.sequences.v12.5/39947.protein.sequences.v12.5.fa.gz |
| UniProt, rice | protein annotation, Pfam domains | https://www.uniprot.org/taxonomy/39947 |
| KEGG, organism `osa` | pathways | https://rest.kegg.jp/link/pathway/osa |
| Ensembl Plants BioMart | RAP to NCBI gene IDs | https://plants.ensembl.org/Oryza_sativa/Info/Index |
| JASPAR 2026 CORE plants | promoter motifs | https://jaspar.elixir.no/downloads/ |
| PlantTFDB / PlantRegMap | rice TF binding motifs | https://plantregmap.gao-lab.org/download.php |
| OneGenome-Rice | DNA language model | https://huggingface.co/ZhejiangLab/OneGenome-Rice |
| ESM-2 650M | protein language model | https://huggingface.co/facebook/esm2_t33_650M_UR50D |
| Qwen2.5 14B (Ollama) | reading papers for labels | https://ollama.com/library/qwen2.5 |
| RicePilaf | interval comparison | https://github.com/bioinfodlsu/rice-pilaf |
| NCBI SRA, DDBJ | raw RNA-seq reads; accessions are in `data/metadata.csv` | https://www.ncbi.nlm.nih.gov/sra, https://www.ddbj.nig.ac.jp/ |

KEGG does not permit bulk redistribution of its data, so KEGG-derived features are released as a
script that rebuilds them, not as files.

## Not included

- **The bulk data files.** They are at the Zenodo DOI above, not in this repository. The figures,
  supplementary tables and per-panel source data are here, under `submission/`.
- **Figure-making scripts.** Stage 7 (`figures`) of `rice_master.sh` needs `rice_figures.R`, so the
  master script's file check will stop without it.
- **The manuscript** and its supplemental text and tables.
- Caches, backups and temporary files.

## Licence

Code in this repository is released under the MIT licence (see `LICENSE`). The deposited data are
released under CC BY 4.0, except where a source licence restricts redistribution.
