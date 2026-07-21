# Generative AI Usage Log

## Tools used

- Antigravity
- OpenAI Codex
- ChatGPT

## Project-stage log

### 1. Topic and dataset selection

**Tools:** Antigravity and Codex  
**AI use:** Discussed possible executable project structures and candidate methods.  
**My decision/judgement:** I selected CLIP as the target paper and CIFAR-100 as the evaluation dataset.

### 2. Project setup

**Tools:** Antigravity and Codex  
**AI use:** Created the project structure, dependency configuration, scripts, and experiment configuration.  
**My decision/judgement:** I accepted the final project structure used for submission.

### 3. Code implementation

**Tools:** Antigravity and Codex  
**AI use:** Generated and modified the code for feature extraction, zero-shot evaluation, linear-probe training, residual-adapter training, evaluation, result aggregation, and figure generation.  
**My decision/judgement:** I did not independently write or inspect every line of source code.

### 4. Experiment execution

**Tools:** Antigravity and Codex  
**AI use:** Ran server commands, resolved implementation or environment problems, executed the experiment matrix, and collected output files.  
**My decision/judgement:** I did not personally execute the server commands. I checked that result files and figures were produced and did not appear obviously abnormal.

### 5. Result presentation

**Tools:** Antigravity and Codex  
**AI use:** Generated CSV summaries, accuracy plots, training curves, class-level comparisons, and prediction galleries.  
**My decision/judgement:** I decided which outputs and figures should be included in the final materials.

### 6. Initial report drafting

**Tools:** Antigravity and Codex  
**AI use:** Generated the initial LaTeX report and submission materials.  
**My decision/judgement:** I did not initially read or verify every paragraph of the generated draft.

### 7. Method explanation

**Tool:** ChatGPT  
**AI use:** Explained CLIP zero-shot inference, the role of prompts, conventional linear classifiers, linear probes, and residual adapters through controlled comparisons.  
**My decision/judgement:** I confirmed that CLIP uses prompt-derived class vectors, that a linear probe learns a new target-dataset classifier, and that the adapter changes image features while retaining prompt-based classification.

### 8. Failure-analysis revision

**Tool:** ChatGPT  
**AI use:** Distinguished observed prediction failures from unsupported causal claims and reorganized the analysis into zero-shot failures and adapter-induced regressions.  
**My decision/judgement:** I selected this structure and agreed that resolution should remain a limitation and follow-up experiment rather than a proven cause.

### 9. Final report refinement

**Tool:** ChatGPT  
**AI use:** Rewrote the method understanding, failure analysis, limitations, discussion, AI disclosure, and source-code sections; checked consistency with the saved CSV results and source code.  
**My decision/judgement:** I reviewed and accepted the central explanations and the explicit disclosure of the division of work.

### 10. Packaging

**Tools:** Antigravity, Codex, and ChatGPT  
**AI use:** Organized the report, log, source code, results, figures, and reproduction materials into final archives.  
**My decision/judgement:** I made the final submission decision and published the source repository at https://github.com/0hickenduck/visual-media-clip-adapter.

## Summary of responsibility

Generative AI was used extensively for implementation, experiment execution, analysis support, report drafting, and packaging. My main contributions were selecting CLIP and CIFAR-100, performing a high-level sanity check of the generated outputs, deciding which materials to submit, and reviewing the final conceptual explanation and failure-analysis structure.

I do not claim independent authorship of every line of code or complete manual verification of the implementation. Unsupported causal statements were removed or weakened during the final review. The quantitative values in the final report were cross-checked against the saved `results/all_results.csv` and `results/summary_results.csv` files during report refinement.
