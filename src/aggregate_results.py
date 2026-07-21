from __future__ import annotations
import argparse
import pandas as pd
from common import artifact, load_config
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='configs/default.yaml');a=p.parse_args();cfg=load_config(a.config);r=pd.read_csv(artifact(cfg,'results','all_results.csv'), na_values=['na'])
 trained=r[r.method!='zero_shot'];summary=trained.groupby(['method','shots']).agg(top1_mean=('test_top1_accuracy','mean'),top1_std=('test_top1_accuracy','std'),top5_mean=('test_top5_accuracy','mean'),top5_std=('test_top5_accuracy','std'),validation_mean=('best_validation_accuracy','mean'),parameters=('trainable_parameters','first')).reset_index()
 zero=r[r.method=='zero_shot'];summary=pd.concat([zero.assign(top1_mean=zero.test_top1_accuracy,top1_std=0,top5_mean=zero.test_top5_accuracy,top5_std=0,validation_mean=float('nan'),parameters=0)[summary.columns],summary],ignore_index=True);summary.to_csv(artifact(cfg,'results','summary_results.csv'),index=False)
 a16=summary[(summary.method=='adapter')&(summary.shots==16)].iloc[0]; z=summary[summary.method=='zero_shot'].iloc[0]; outcome='improved' if a16.top1_mean>z.top1_mean else 'did not improve on zero-shot CLIP'
 report=("# Experimental Summary\n\n"
 "## What was implemented\n\nZero-shot `openai/clip-vit-base-patch32`, a frozen-feature linear probe, and a 64-dimensional residual MLP adapter (alpha=0.2) were evaluated on CIFAR-100. Image and text encoders remained frozen; all trained methods used cached normalized image features and frozen normalized text features.\n\n"
 "## Main quantitative result\n\n"
 f"Zero-shot CLIP reached **{z.top1_mean:.4f}** top-1 test accuracy. The 16-shot residual adapter averaged **{a16.top1_mean:.4f} ± {a16.top1_std:.4f}** across seeds, so it **{outcome}** at that budget. Full seed-level results and timings are in `all_results.csv`; aggregates are in `summary_results.csv`.\n\n"
 "## Interpretation and limitations\n\nThe experiment holds the CLIP backbone, text prompts, test split, optimizer family, and validation protocol fixed. Only the labeled training examples and frozen-feature head differ. Few-shot outcomes may vary with split seed; validation-based early stopping is used and no hyperparameters are selected on test accuracy. CIFAR-100's 32×32 source resolution and the small labeled budgets limit the conclusions. Class-level gains and regressions, training curves, and deterministic prediction changes are included in the saved figures.\n")
 (artifact(cfg,'results','experimental_summary.md')).write_text(report)
 print(summary.to_string(index=False))
if __name__=='__main__':main()
