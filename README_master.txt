rice_master bundle 2026-11-20 - the whole pipeline, first layer + second layer
(rice_pipeline.py is not in it: keep yours as it is)

WHAT RUNS (one command: bash rice_master.sh)
  1 pipeline       rice_pipeline.py (yours, unchanged): data, features, language-model labels, trees
  2 contribution   rice_contribution.py: how much each data type adds
  3 ensemble       rice_ensemble.py: FIRST LAYER - trees, unified formula, network, graph neural network
                   and their learned mix, per category
  4 layer2         rice_layer2.py: SECOND LAYER - your combo rules on top of the first layer's scores. Per
                   category it is kept only if it predicts better in cross-validation (AUPRC up by 0.005 or
                   more, and better in 95% or more of 1,000 bootstrap resamples); otherwise the first layer stays
  5 figures        rice_figures.R: every figure (PDF + TIFF), paged by group; FigL1-L2 for the second layer
  6 examples       rice_examples_excel.py: example genes, explained (final calls)
  7 sourcedata     rice_source_data.py: the numbers behind every figure, one Excel sheet per figure

NEW IN 2026-11-20
  function_categories.tsv  goes to data/. Still 77 categories in 9 groups. New lines for the language model:
                           salicylic acid = ICS synthesis, NPR1/NH1, NPR3/4, WRKY45, SAR; against biotrophs
                           and hemibiotrophs (Xoo, blast). jasmonate = JA-Ile, COI1-JAZ-MYC2, ISR; against
                           necrotrophs, chewing insects, wounding; in rice also blast and Xoo. fungal disease
                           and insect resistance say which pathogens and insects. SA and JA keywords added.
  layer2_rules.tsv         goes to data/. The rules you ticked in the sheet: 59 pair rules + 124 single links
                           (SA/JA revision included). Edit it to change the rules.
  rice_layer2.py           NEW: the second layer. Results in output/layer2/ (layer2_calls.csv = the final calls)
  rice_ensemble.py         saves its folds (ensemble_folds.csv), so both layers hold out the same genes
  rice_figures.R           FigL1 (gain per target, kept or not, calls changed), FigL2 (what each target relies
                           on); D1-D8 now show the final calls
  rice_examples_excel.py   final calls; a second-layer call is explained by its rules
  rice_master.sh           the layer2 stage; checks the rules file before it starts
  rice_clean.py            keeps rice_layer2.py and data/layer2_rules.tsv
  unchanged: rice_contribution.py, rice_source_data.py

RUN EVERYTHING FROM SCRATCH
  cd ~/rice_pipeline
  bash rice_master.sh stop                         # if a run is still going
  cp /mnt/c/Users/YOUR_NAME/Downloads/rice_master_2026-11-20.tar.gz .     # where your browser saved it
  cp data/function_categories.tsv data/function_categories_before_2026-11-20.tsv   # backup
  tar xzf rice_master_2026-11-20.tar.gz
  mv function_categories.tsv layer2_rules.tsv data/
  python rice_clean.py                             # shows the plan; changes nothing
  python rice_clean.py --go                        # moves old results to ../rice_pipeline_old_<date>; type yes
  cat master_pipeline_args.txt                     # your options (e.g. --llm-model qwen2.5:14b); edit if needed
  curl -s localhost:11434/api/tags | head -c 200   # Ollama answers? if not: ollama serve
  python rice_layer2.py --check                    # all 183 rules usable?
  nohup bash rice_master.sh > master.log 2>&1 &    # start; you can close the terminal
  bash rice_master.sh status                       # where it is, any time
  It takes long (likely 1-3 days): the language model reads every studied gene again (new definitions),
  then 77 categories are trained in the pipeline, the contribution step and the ensemble. The second layer
  takes minutes.
  rice_clean.py keeps the GPU caches (OGR and ESM-2 embeddings, BLAST): the results are the same, many hours
  are saved. To redo those too: python rice_clean.py --go --everything

CHANGE THE RULES LATER (minutes, nothing else is redone)
  edit data/layer2_rules.tsv  (delete a line = drop a rule; names exactly as in data/function_categories.tsv)
  python rice_layer2.py --check
  nohup bash rice_master.sh --from layer2 > master.log 2>&1 &

RESULTS
  output/layer2/layer2_calls.csv           FINAL calls: second layer where it was kept, first layer elsewhere
  output/layer2/layer2_summary.csv         per target with rules: AUPRC first vs second layer, kept or not, why
  output/layer2/layer2_rules_used.csv      every rule: used or not, and its weight
  output/ensemble/                         first layer: the four models and their mix
  output/rice_gene_master_table.csv, output/gene_function_table.csv    the pipeline's main tables
  output/figures/*.pdf, *.tiff             every figure (_p1, _p2 = pages)
  output/figures/figure_source_data.xlsx   the numbers behind every figure
  output/figures/example_genes.xlsx        example genes, explained
