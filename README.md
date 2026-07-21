# Failure Analysis and Few-Shot Adaptation of Frozen CLIP on CIFAR-100

This project compares three ways to use frozen `openai/clip-vit-base-patch32` representations on CIFAR-100:

1. **Zero-shot CLIP:** compares image features directly with prompt-derived text features.
2. **Linear probe:** trains a new `512 -> 100` linear classifier and does not use text features for the final decision.
3. **Residual adapter:** trains a bottleneck MLP that modifies image features while retaining the frozen prompt-derived text classifier.

The CLIP image and text encoders are never fine-tuned. Image embeddings are extracted once and cached; all trained experiments operate on those cached embeddings.

## Main result

Zero-shot CLIP reached **64.17%** top-1 accuracy. The 16-shot residual adapter reached **69.85% ± 0.49%** across three seeds, while the 16-shot linear probe reached **60.42% ± 0.37%**.

## Reproduce

The original server configuration is stored in `configs/default.yaml`. Update `paths.artifact_root` and `paths.data_root` when running on another machine.

```bash
uv sync
bash scripts/run_smoke_test.sh
bash scripts/run_all.sh
```

The full experiment matrix contains one zero-shot run and 18 trained runs:

- methods: `linear_probe`, `adapter`
- shots per class: `1`, `4`, `16`
- seeds: `0`, `1`, `2`

## Important files

- `report.pdf` - compiled report
- `report_assets/report.tex` - LaTeX source
- `GENERATIVE_AI_USAGE_LOG.md` - AI usage disclosure
- `results/all_results.csv` - all run-level measurements
- `results/summary_results.csv` - mean and standard deviation across seeds
- `src/` - implementation
- `scripts/run_all.sh` - full reproduction script

## Adapter definition

```text
normalize((1 - alpha) * f + alpha * W2(ReLU(W1(f))))
```

The bottleneck dimension is 64 and `alpha = 0.2`. The adapted image feature is compared with frozen normalized CLIP text features using the original CLIP logit scale.

## Development disclosure

The implementation, experiment execution, report drafting, and packaging were developed extensively with generative AI assistance. See `GENERATIVE_AI_USAGE_LOG.md` and the report section **Use of Generative AI** for the detailed division of work.
