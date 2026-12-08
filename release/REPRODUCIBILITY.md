# Reproducing arXiv v1

The release uses the completed-directory definition in Appendix G. Each manifest row identifies a unique benchmark and run path, its matching shell plan and line, the count and size of its stored files, and the training time recorded in its logs. A missing training time is represented by JSON null. Multiple jobs can share a shell script. Diagnostic and evaluation jobs with a completion marker are included in the published count.

| Benchmark | Completed directories | With recorded training time | Logged hours |
|---|---:|---:|---:|
| GSM8K | 365 | 306 | 483.3 |
| MATH | 73 | 25 | 71.4 |
| Code | 99 | 60 | 100.5 |
| Total | 537 | 391 | 655.2 |

Use the source from the **arxiv-v1** tag together with its **artifacts.tar.gz** asset. The archive contains 4,321 original data and output files, plus the run index, compute summary and file hashes. These records have the same bytes as their counterparts in the earlier release. This version excludes the 37 stronger-teacher MATH pilot runs and their dedicated inputs and baseline, and a separate unused NuminaMath screening file. The stronger-teacher GSM8K study and the Yi samples used to select MATH problems for sibling generation are included.

[Source, arXiv v1 tag](https://github.com/liyu2195/imitation-and-selection/tree/arxiv-v1) · [Data archive](https://github.com/liyu2195/imitation-and-selection/releases/download/arxiv-v1/artifacts.tar.gz) · [Paper and Appendix G](https://arxiv.org/html/2612.11691v1)

## CPU reproduction

Extract the archive into a fresh checkout. Run `python3 code/verify_release.py --root .` before rebuilding. It checks individual files, run membership and recorded time. The 48 pooled analyses feed 14 generated table files and the numeric macros used by the text and the three inline appendix tables. The repository includes the official v1 PDF. All 38 files from the arXiv v1 source submission, including the ten published figure PDFs, are byte-identical in this tag. Training checkpoints, complete rejection-sampling replies and full RL reply text were not distributed.

The reference figure files were produced with two versions of Matplotlib. From the checkout root, the following uses Python 3.12 for analysis and recreates both plotting environments. An installed `latexmk` also enables local typesetting.

```bash
python3.12 -m venv .venv-analysis
python3.12 -m venv .venv-figure6
.venv-analysis/bin/python -m pip install numpy matplotlib==3.11.2
.venv-figure6/bin/python -m pip install matplotlib==3.10.1
PATH="$PWD/.venv-analysis/bin:$PATH" FIG6_PYTHON="$PWD/.venv-figure6/bin/python" bash paper/rebuild_all.sh
```

A fresh build from this archive reproduced all 48 pooled JSON files, 14 generated tables, 11,101 numeric macros and their provenance byte for byte. All ten regenerated figures matched the published pixels at both 180 and 300 dpi, with identical extracted text.

## Reading the published values

- The headline label audit uses GSM8K training rows, one rejection-sampling round, eight student–teacher files and a 10% audit budget. The unaudited runs kept 481 wrong labels and the all-true baseline kept 349. Reachable-first auditing reduced the count to 376 and disagreement-first to 453. The published estimator rounds each run's rate to four decimal places before pooling, which yields the displayed **79% and 21%**. Pooling the integer counts gives **105/132** and **28/132**, or **79.55% and 21.21%**. In a separate appendix condition, random auditing for high-rate 150-step RL removes 14/65, or 21.54%, displayed as 21% by the published estimator.
- The held-out 450-step RL audit compares two students on 331 variants from 222 parent problems. The policies differ by 33 teacher-error answers across 662 student–variant observations, or **4.98 percentage points**. Paired resampling over parent problems gives the printed **+5.0 [1.8, 8.4]**.
- Figure 2's earring example is parent `106411`, sibling `s:106411_1`. The source checks a matched LoRA seed-3 run pair yielding **30/60**, with the exact paths in `paper/specs/figure2_example.json`. Full fine-tuning also yields 30/60. The default LoRA pair and seed 2 yield 30/30. The v1 caption does not specify a seed.
- In the GSM8K crossover, a given wrong label is exposed in one file and corrected in the other. Each file has 1,062 wrong labels on disjoint sets of rows, so the files differ on 2,124 of 7,473 labels. This is the randomized design described in the methods.
- The GSM8K and MATH main tables' 24 point estimates agree with calculations from individual predictions at the published precision. Rounding only at the end changes the last displayed decimal by 0.1 percentage point in 13 audited appendix cells across three tables. The detailed comparison records the published precision and full-precision calculation. Additional bootstrap limits were not independently recalculated at a different numerical precision.

[Counts and rounding checks](record-checks.json) · [Published tables and figures](https://arxiv.org/html/2612.11691v1)
