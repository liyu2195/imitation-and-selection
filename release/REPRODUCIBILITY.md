# Reproducing arXiv v2

The release uses the completed-directory definition of arXiv v1. Each manifest row identifies a unique benchmark and run path, its study, its matching shell plan and line, the count and size of its stored files, and the training time recorded in its logs. A missing training time is represented by JSON null. Multiple jobs can share a shell script. Diagnostic and evaluation jobs with a completion marker are included in the count. The compute paragraph of Appendix L counts the randomized panel and names the distill-then-RL pipeline as outside its counts.

| Study | Benchmark | Completed directories | With recorded training time | Logged hours |
|---|---|---:|---:|---:|
| Randomized panel | GSM8K | 365 | 306 | 483.3 |
| Randomized panel | MATH | 73 | 25 | 71.4 |
| Randomized panel | Code | 99 | 60 | 100.5 |
| Randomized panel | Total | 537 | 391 | 655.2 |
| Distill-then-RL pipeline (Section 6) | GSM8K | 32 | 21 | 88.8 |

Use the source from the **arxiv-v2** tag together with its **artifacts.tar.gz** asset. The archive contains 4,719 data and output files, plus the run index, compute summary and file hashes. The 4,321 files of the arXiv v1 archive are among them with the same bytes. Version 2 adds 398 files: the 32 pipeline runs and their label files; the 16 sampled answers per training problem of the first rejection-sampling round in 24 panel runs, without their text; and the 162 files of the public-checkpoint study of Section 5. Like the arXiv v1 archive, it leaves out the 37 stronger-teacher MATH pilot runs with their dedicated inputs and baseline, and the unused NuminaMath screening file. Completed directories that no analysis of the paper reads are not in the archive.

[Source, arXiv v2 tag](https://github.com/liyu2195/imitation-and-selection/tree/arxiv-v2) · [Data archive](https://github.com/liyu2195/imitation-and-selection/releases/download/arxiv-v2/artifacts.tar.gz) · [Paper](https://arxiv.org/abs/2612.11691v2)

## CPU reproduction

Extract the archive into a fresh checkout. Run `python3 code/verify_release.py --root .` before rebuilding. It checks individual files, run membership and recorded time. The repository includes the arXiv v2 PDF as `paper/paper.pdf`. Training checkpoints, complete rejection-sampling replies and full RL reply text were not distributed.

The stored analyses and figures were produced with Python 3.13, NumPy 2.5.3, SymPy 1.14.0 and Matplotlib 3.11.2. From the checkout root, the following recreates that environment. An installed `pdflatex` also typesets the manuscript.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.3 sympy==1.14.0 matplotlib==3.11.2
PATH="$PWD/.venv/bin:$PATH" bash paper/rebuild_all.sh
```

A fresh build from this archive reproduced, byte for byte, the 78 pooled JSON files that the command writes, the output of the theorem checks, the 36 generated table files, the 11,653 numeric macros of the 5 macro files and their provenance. All ten regenerated figures matched the published pixels at both 180 and 300 dpi, with identical extracted text, and the typeset manuscript has the same text as the arXiv v2 PDF on each of its 35 pages. Apart from Python's bytecode caches, the rebuild writes only under `paper/`.

## What the rebuild reads as stored

- `paper/res/e5a_summary.json` holds the rollout trace that Figure 1a draws, and `paper/res/wild_uptake_split.json` the split of the public uptake by answer format. No script in this repository rewrites them.
- The result files of the public-checkpoint study under `wild/e1`, `wild/e6out`, `wild/e7`, `wild/e8` and `wild/e9` are read as stored. The scripts that wrote them are in `wild/`; they need `math-verify` and the sampled answers in the archive.
- `paper/v2/v28_tab_body.tex` and `paper/v2/v28_tab_audit.tex` are source files. The first prints the cells of the generated `paper/v2/v24t_tab_body.tex` beside columns of macros, and `paper/v2/tables_v24.py` checks them cell for cell on every rebuild. Every cell of the second is a macro.
- `paper/provenance.json` gives the source file and key of the macros of `paper/nums.tex` and `paper/v2/nums_v2.tex`. The macros of `paper/v2/nums_v24.tex`, `nums_v26.tex` and `nums_v28.tex` are written by three short scripts that name each source in the line that reads it.

## Records of arXiv v1

[record-checks.json](record-checks.json) holds the counts and rounding checks recorded for arXiv v1, and the [arxiv-v1 tag](https://github.com/liyu2195/imitation-and-selection/tree/arxiv-v1) holds its reproduction notes. The pooled analyses they cover are unchanged in this release: a fresh rebuild writes the same bytes for 47 of the 48 pooled files of arXiv v1; `gsm_test.json` gains 25 rows for runs of the pipeline and keeps every earlier row.
