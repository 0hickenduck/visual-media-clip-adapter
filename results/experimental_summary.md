# Experimental Summary

## What was implemented

Zero-shot `openai/clip-vit-base-patch32`, a frozen-feature linear probe, and a 64-dimensional residual MLP adapter (alpha=0.2) were evaluated on CIFAR-100. Image and text encoders remained frozen; all trained methods used cached normalized image features and frozen normalized text features.

## Main quantitative result

Zero-shot CLIP reached **0.6417** top-1 test accuracy. The 16-shot residual adapter averaged **0.6985 ± 0.0049** across seeds, so it **improved** at that budget. Full seed-level results and timings are in `all_results.csv`; aggregates are in `summary_results.csv`.

## Interpretation and limitations

The experiment holds the CLIP backbone, text prompts, test split, optimizer family, and validation protocol fixed. Only the labeled training examples and frozen-feature head differ. Few-shot outcomes may vary with split seed; validation-based early stopping is used and no hyperparameters are selected on test accuracy. CIFAR-100's 32×32 source resolution and the small labeled budgets limit the conclusions. Class-level gains and regressions, training curves, and deterministic prediction changes are included in the saved figures.
