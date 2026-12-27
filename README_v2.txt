RICE PIPELINE - VERSION 2 UPDATE (2026-11-25)
=============================================

WHAT IS NEW
-----------
1. rice_final.py  (new stage 5 "final")  - THE FINAL PREDICTIONS
   Every gene gets one line in output/final/final_predictions_all_genes.xlsx (and .csv):
     - Best_guess: the predicted function as general -> specific (abiotic stress -> drought), never "(any)"
     - Probability, Precision_in_testing, Lift_vs_chance (how many times better than chance)
     - Confidence: High (>= 0.7), Call (>= 0.5), Best guess (a lead to test), General only, No clear signal,
       Not predicted (transposon-related)
     - Runner_up, Other_calls, Main_data_type, Evidence (the facts behind the guess), Model_test (how well
       that category is predicted in testing), Caution, and an Abstract that says all of it in a few sentences
   Your rules:
     - the first layer decides; layer 2 (your combo rules) only breaks near-ties: when the top categories are
       within 0.05 in probability, layer 2 orders them (column Layer2 says when it did)
     - specific categories first; one step narrower (fungal disease under disease resistance) when the
       narrower one keeps at least 80% of the probability
     - the general category only when the best specific one is very weak (probability under 0.05, or under
       2 times chance) and the general one is not; if both are very weak: "No clear signal"
   Other files: final_calls.csv (the final calls; figures and examples read it), final_tiebreaks.csv (every
   near-tie and whether layer 2 changed the order), final_summary.csv, final_columns.csv (what each column
   means; also the sheet "How to read" in the Excel file).

2. rice_omics_check.py  (new stage 6 "omicscheck")  - KNOWN GENES RE-EXAMINED BY OMICS
   The function model is trained again with only one group of data at a time (a "witness"), with
   cross-validation, so every known gene is scored by a model that never saw its own label:
     omics witness:    co-expression, tissue co-expression, STRING links, promoter motifs, known TF binding sites
     sequence witness: protein domains, BLAST relatives, protein embedding, OGR DNA embedding, gene/protein structure
     left out:         GO slim + KEGG and chromosome region (they carry existing annotation)
   Outputs in output/omics_check/:
     witness_performance.csv  how well each witness predicts each category (verdicts only where AUROC >= 0.65)
     known_gene_verdicts.csv  per known gene and category: agree / weak / conflict for each witness, combined,
                              and where the label came from (keyword rules, language model, both)
     extra_functions.csv      functions the papers do not mention but a witness predicts (probability >= 0.5)
     extra_function_map.csv   literature category -> suggested category, with example genes
     tradeoff.csv             disease resistance <-> seed, grain and yield: growth-defence trade-off candidates
     positive_controls.csv    IPA1 / OsSPL14 / WFP and Pigm: their rows
     conflict_evidence_types.csv  for each conflict, the kind of evidence in its papers (mutant, RNAi,
                              overexpression, natural variation ...), read by Ollama; every answer must quote
                              the paper, or it is dropped
   A conflict is a reason to re-check a paper, never proof that it is wrong.

3. Changed scripts
   rice_master.sh         9 stages now: ... layer2, final, omicscheck, figures, examples, sourcedata
   rice_examples_excel.py the final calls; the abstract of every example gene; names general -> specific
                          without "(any)"
   rice_figures.R         reads the final calls (two file names changed)
   rice_clean.py          knows the new scripts and the new language-model cache
   rice_layer2.py         its description only (it no longer decides)
   Unchanged: rice_pipeline.py, rice_contribution.py, rice_ensemble.py, rice_source_data.py

TESTED HERE (synthetic test project)
   - all four best-guess rules: a narrower category, a near-tie broken by layer 2, general only, no clear signal
   - the evidence text, the Excel files, and the master run from stage 5 to 9
   - the omics check found the planted signals: categories planted in expression, STRING or promoter motifs
     were recognised by the omics witness only (AUROC about 1.0 vs 0.5), the one planted in a protein domain
     by the sequence witness only, and the no-signal control category got no verdict
   - the evidence-type reading with a stand-in language model: answers whose quote is not in the paper, and
     kinds not on the list, are dropped
   - R is not installed here: the R change was checked by reading only (two file names)

HOW LONG (real data, rough)
   final: a few minutes. omicscheck: about two cross-validations of the function step (hours), plus Ollama
   reading up to 400 conflicts (1-2 hours). To skip the reading: OMICS_EVIDENCE=0 bash rice_master.sh ...

NOT IN THIS UPDATE
   The new figure set with full legends (sections 1-5 of your plan) comes next; it will read these outputs.
   Until then the figures are the version-1 ones (they still show "(any)" in some category names).
