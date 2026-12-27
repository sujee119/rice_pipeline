# Rice gene function prediction

Predicts functions for the 55,986 rice (MSU7) gene loci from co-expression, protein, promoter,
network and DNA-embedding evidence. This repository holds the pipeline code and the files it
generated. Third-party data are not copied here; download them from the links below.

## Contents

| Path | What it is |
|---|---|
| `rice_pipeline.py`, `rice_ensemble.py`, `rice_layer2.py`, `rice_final.py`, `rice_omics_check.py`, ... | pipeline stages |
| `rice_master.sh`, `setup_env.sh` | run all stages; build the environment |
| `README_master.txt`, `README_v2.txt` | how to run, and what each stage writes |
| `data/` | sample sheet, conditions, function categories, layer 2 rules, gene coordinates, and `reads.csv.gz` (expression matrix quantified here from public reads) |
| `features/`, `ogr_embeddings/` | computed features |
| `output/` | results; start with `output/final/`. `output/full/README.csv` describes the full lists |
| `output_mix/` | the four-model-mix view of the results (mostly links into `output/`) |
| `manuscript_figures/` | main and supplementary figures |
| `ricepilaf_data/` | comparison tables made against RicePilaf |
| `gene_module_galaxy_map.html` | interactive module map (download, then open in a browser) |

## Data to download

File names and locations the pipeline expects are listed at the top of `rice_pipeline.py`.

| Source | Used for | Link |
|---|---|---|
| MSU Rice Genome Annotation Project, release 7 | genome, gene models, locus information, GO slim | https://rice.uga.edu/download_osa1r7.shtml |
| RAP-DB (IRGSP-1.0) | proteins, annotation, RAP-MSU ID table | https://rapdb.dna.naro.go.jp/download/irgsp1.html |
| funRiceGenes | characterised genes, families, keywords, papers | https://github.com/funRiceGenes/funRiceGenes.github.io |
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

## Not included

- **Figure-making scripts.** Stage 7 (`figures`) of `rice_master.sh` needs `rice_figures.R`, so the
  master script's file check will stop without it.
- **Generated files over GitHub's 100 MB limit:** `ogr_embeddings/embeddings.npy` (439 MB) and
  `features/esm/embeddings.npy` (287 MB). The `embed` and `protein-embed` steps rebuild them.
- **Output tables that only reformat source databases** (papers and abstracts, keywords, UniProt, KEGG
  links). The pipeline rebuilds them.
- The manuscript and its supplemental text and tables.
- Caches, backups and temporary files.

Unpack the `.csv.gz` files in `data/` and `output/` with `gunzip` before running the pipeline.
