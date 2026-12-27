# Manuscript figures and tables - Rice Science format

Rebuilt 2026-12-26 from the four-model-mix run, to the Rice Science
guide for authors. Copied here, not moved: the pipeline still writes to
output/figures, output_mix/figures and output/paper_figures.

Figure specification applied (Rice Science section 3.1):
  width 170 mm (2-column maximum; was 180 mm)
  all text inside figures in Arial, 7.5 pt
  panel labels A, B, C in Arial 8 pt, not bold
  every rule at least 0.77 pt (the 0.75 pt minimum)
  600-dpi LZW TIFF + vector PDF, full colour, no frame
  Title Case throughout; acronyms (AUROC, AUPRC, ECE, UV, KEGG) left as they are
  no title inside any figure: the legend carries it
  in-figure captions wrapped so they cannot run off the page

main/            Figures 1-6, as numbered in the manuscript body
supplementary/   Supplementary Figures S1-S25 (20 of 25 exist)
tables/          Tables 1-8, exported from the manuscript as CSV
Supplemental_Data.docx   the single supplemental file the journal asks for
                 (section 2.4): all supplementary figures with their legends,
                 plus the supplementary table list. 48 pages.
MANIFEST.csv     every file with its size

## Still missing - these files do not exist anywhere in the project

Figure 1 is PNG only: the graphical abstract, extracted from the manuscript at
1833 x 965 px. No source file exists, so it is not at 300 dpi for print.

Supplementary Figures S6, S15, S17, S23 and S25 have legends in the manuscript
but were never produced by any script (FigS_baselines, FigS_tiebreaks,
FigS_tissue_reliability, FigS_signatures, FigS_conflicts).

Supplementary Tables S1-S5 are described in the manuscript but were never built.
S2 needs data/metadata.xlsx, which is absent; S4 needs download dates only the
authors have; S1, S3 and S5 could be built from files that do exist.

The body cites a Figure 7 twice and carries a Figure 7 legend, but no such
figure was ever drawn. Its numbers are in omics_check/.

## Still to supply in the manuscript

Corresponding author telephone and e-mail; funding; authors' contributions;
acknowledgements. In-text citations are still numeric superscripts while the
reference list is author-date.
