# Muon–OpenBookQA Optimization

Reproducible course project studying **Muon, AdamW, and SGD-W** for full fine-tuning of **SmolLM2-135M** on **OpenBookQA**, together with controlled convergence experiments and a 22-page LaTeX report in an Acta Automatica Sinica-inspired journal layout.

## Headline results

All methods use the same model, data split, effective batch, training budget, and validation-only model-selection rule. Each method has three learning-rate tuning runs and three formal seeds (17, 29, 43).

| Method | Best test accuracy | Best answer NLL | Formal seeds |
|---|---:|---:|---:|
| AdamW | 49.20% ± 1.20 pp | 1.1909 | 3/3 |
| Muon + auxiliary AdamW | **51.73% ± 1.68 pp** | **1.1513** | 3/3 |
| SGD-W + auxiliary AdamW | 35.33% ± 2.80 pp | 1.3500 | 3/3 |

The Muon–AdamW paired accuracy differences are **+3.6, −0.6, and +4.6 percentage points**. This is descriptive evidence from three seeds, not a significance claim. The selected AdamW and Muon learning rates lie on the upper boundary of their respective grids. See the report for all limitations.

## Repository layout

```text
.
├── 2026_10_Muon知识QA优化大作业/   # Original AdamW/Muon training and evaluation
├── 2026_11_优化补充实验/           # SGD-W, controlled theory, and independent checks
├── report/                        # 22-page journal-style report, source, class, and figures
├── scripts/                       # Snapshot integrity and public-snapshot checks
├── verify.py                      # Offline verification entry point
└── 2026_12_复现说明.md             # Detailed Chinese reproduction guide
```

The two experiment directories must remain siblings. `MUON_SOURCE_ROOT` can override the original project location.

## Offline verification (no training or model download)

Use Python 3.9–3.10. The original runtime was Python 3.9.24, PyTorch 2.1.2+cu118, and Transformers 4.41.0.

```bash
pip install -r 2026_10_Muon知识QA优化大作业/code/2026_10_requirements.txt
python verify.py
```

The entry point runs:

1. 12 synthetic implementation checks;
2. recomputation of 9,000 predictions from 18 test-evaluation files;
3. reconstruction of 9 tuning and 9 formal training logs;
4. 17 controlled SGD configurations and 4,096 independent random trajectories.

These checks do **not** retrain the formal models. The included results support independent recomputation; they are not represented as a fresh rerun on another machine.

## Full reproduction

See [the detailed Chinese guide](2026_12_复现说明.md). Model weights and training checkpoints are excluded. A fresh full run requires downloading SmolLM2-135M, a compatible GPU environment, and at least 5 GiB of free disk space. Do not overwrite the included reference results.

To rebuild the report:

```bash
cd report
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

## Evidence boundaries

- Best checkpoints and learning rates are selected only by validation answer NLL; test results are not used to revise the selection.
- SGD-W changes hidden-matrix updates only; other parameters still use auxiliary AdamW. It is not whole-model pure SGD.
- The exact-polar convergence theorem does not directly cover random reshuffling, momentum, finite-step Newton–Schulz, clipping, and auxiliary AdamW used in the real QA system.
- Controlled quadratic experiments verify formulas under their stated assumptions; they do not prove convergence of the full QA network.
- External large-scale Muon efficiency claims are not reproduced here.

## Third-party materials

- Muon upstream snapshot: KellerJordan/Muon commit `f98f1cacc0263b04290753e32be8d498c1efc806`; its MIT license and source notice are retained under the original project's `references/` directory.
- OpenBookQA: official release, normalized into the included JSONL files. See the original dataset paper and release for upstream terms.
- SmolLM2-135M: model metadata is included, weights are not. See the Hugging Face model card for model terms.
- Journal layout: adapted from the official Acta Automatica Sinica Chinese LaTeX class (LPPL notice retained in `report/aas-xelatex.cls`) for XeLaTeX. Template page: https://www.aas.net.cn/news/lunwenmoban.htm . This is a course manuscript, not a claim of journal submission or acceptance.

## Report

The public report has a de-identified first-page course cover. Physical page 2 starts the bilingual-title/abstract journal manuscript; the main text is two-column and the four appendices are single-column. It contains no student name, student ID, school affiliation, advisor information, email address, or workstation path. The local personalized backup is not published.

- [PDF](report/main.pdf)
- [LaTeX source](report/main.tex)
- [Rendered page overview](report/contact_sheet.png)
