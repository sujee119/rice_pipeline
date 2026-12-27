# output_mix - the four-model mix fed through rice_figures.R

Built on 2026-12-24 to draw main Figures 2 and 3 from the mix instead of the first-stage model,
after the Results were found to quote the mix (median AUROC 0.743, lift 4.31, AUROC >= 0.70 in 57 of
76) while the figures showed the first-stage model (0.594, 1.73, 12 of 76).

Every entry is a symlink to ../output/, except:
  function_validation.csv   the "all data" rows replaced by ensemble/ensemble_validation.csv's
                            "ensemble" rows (the mix); the "<type> only" rows are unchanged
  function_predictions.csv  a symlink to ensemble/ensemble_probability_ensemble.csv, so the
                            bootstrap intervals are the mix's

ONLY these are valid from this folder, and they are the ones copied to output/paper_figures/:
  Fig2_accuracy_per_category_p1, _p2   main Figure 2 (a lift, b AUROC, c precision in top 10,
                                       d calibration - panel d is on page 1)
  Fig4_strict_tests                    main Figure 3

Every other figure here is a by-product of the same run and MUST NOT be used: figures that compare
models or evidence types (Fig3_data_types, FigE1, FigS_baselines ...) now mix the four-model values
with first-stage ones. Use output/figures/ for those.

Rebuild:  Rscript rice_figures.R output_mix 1000
