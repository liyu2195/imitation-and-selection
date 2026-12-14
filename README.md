# What Verified RL Cannot See

[![arXiv:2612.11691](https://img.shields.io/badge/arXiv-2612.11691-B31B1B)](https://arxiv.org/abs/2612.11691)
[![HF Paper](https://img.shields.io/badge/HF-Paper-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/papers/2612.11691)
[![Release arXiv v2](https://img.shields.io/badge/Release-arXiv_v2-22685B)](https://github.com/liyu2195/imitation-and-selection/releases/tag/arxiv-v2)

![Distillation pulls with weight 1 − p, while rejection sampling and GRPO have zero weight at p = 0. With a 10% audit budget on GSM8K, agreement-first auditing removed 79% of the excess wrong labels on training prompts after one rejection-sampling round, versus 21% for disagreement-first auditing.](paper/figs/mechanism-and-audit.svg)

Code, run plans and stored outputs for the paper by Liang Yue, Lekai Chen, Eric A. Vance, Alvaro Velasquez and Ashutosh Trivedi
(University of Colorado Boulder). This is the release for version 2 of the paper. Version 1 had the title "Imitation Imports a
Teacher's Mistakes; Selection Entrenches the Student's Own"; its source and data are the [arxiv-v1 release](https://github.com/liyu2195/imitation-and-selection/releases/tag/arxiv-v1).

Reasoning models first imitate demonstrations and are then trained by reinforcement learning (RL) on their own samples with a
verified reward. The paper shows that the reward reaches only what the model samples: a group-relative learner takes no gradient from
a prompt's reward until a group of that prompt's rollouts is mixed, some rewarded and some not. It measures this with a crossover
design (each teacher's wrong labels are split at random into two halves, and every student is trained once on a file that keeps half A
wrong and once on a file that keeps half B wrong), on GSM8K, MATH and single-function Python problems from KodCode, with
distill-then-RL runs, and on public RL checkpoints trained on a file with wrong answer keys.

## Data for arXiv v2

The data archive contains **569 completed run directories**. Appendix L counts the 537 of the randomized panel: 365 for GSM8K, 73 for MATH and 99 for code, and the 391 with recorded training time account for 655.2 hours. The other 32 are the distill-then-RL runs of Section 6 on GSM8K; the 21 with recorded training time account for 88.8 hours. The archive also holds the stored outputs of the public-checkpoint study of Section 5. Every run has a unique archive path and an entry in the run index. The 4,321 data files of the arXiv v1 archive are included with the same bytes.

[Hugging Face dataset](https://huggingface.co/datasets/liyu2195/imitation-and-selection) · [Download artifacts.tar.gz](https://github.com/liyu2195/imitation-and-selection/releases/download/arxiv-v2/artifacts.tar.gz) · [Run index](release/runs.jsonl) · [Reproduction notes](release/REPRODUCIBILITY.md)

## Contents

| Path | What it holds |
|---|---|
| `code/` | Data preparation, sampling (vLLM), rejection sampling, GRPO, fine-tuning (LoRA or full), and every analysis |
| `code_bench/` | Builders of the code benchmark: problem pool, signatures, label files, held-out variants |
| `plans/runs/` | Run plans, batch launchers and preparation jobs. The run index identifies a matching plan and line for each stored run |
| `plans/generators/` | The scripts that wrote the plans of the randomized panel |
| `wild/` | The public-checkpoint study: its scripts, the judge's instructions, and the result files the paper reads (`wild/*/*.json`) |
| `paper/` | LaTeX sources (`main.tex`, `v2/v28_body.tex`, `v2/v28_app.tex`), figures, the pooled analyses (`paper/res/*.json`) and the scripts that turn them into the paper |
| `paper/v2/theory/` | The checks of the theorems in exact arithmetic and in simulation (`verify_gate.py`) and their output |
| `release/` | The run index, the compute summary, the hash of every data file and the reproduction notes |
| `artifacts.tar.gz` (release asset) | Label files, the base models' samples, held-out variants, teacher samples, every run's stored outputs, and the public checkpoints' stored answers |

Every number in the paper is a macro in `paper/nums.tex` or `paper/v2/nums_*.tex`, written by `paper/gen_nums.py` and
`paper/v2/gen_nums_v*.py` from the pooled analyses. `paper/provenance.json` gives the source file and key of the 764 macros of
`nums.tex` and `v2/nums_v2.tex` that the text uses; the three short generators `v2/gen_nums_v24.py`, `v2/gen_nums_v26.py` and
`v2/gen_nums_v28.py` name the source of the other 84 line by line. Tables come from `paper/gen_tables.py`, `paper/v2/v24_tables.py`,
`paper/v2/tables_v24.py` and the generators; figures from `paper/v2/make_figs_v*.py`.

## Rebuild every number

From the repository root, place the arXiv v2 release asset beside this README.

```bash
tar xzf artifacts.tar.gz
python3 code/verify_release.py --root .
python3 -m pip install numpy sympy matplotlib==3.11.2
bash paper/rebuild_all.sh
```

This runs on a CPU in about 20 minutes and needs no model. The command recomputes every pooled analysis under `paper/res/` from the
stored outputs, except two small files that it reads as stored (`e5a_summary.json`, the rollout trace of Figure 1a, and
`wild_uptake_split.json`, a cross-check of the public uptake). It reads the result files of the public-checkpoint study
(`wild/e1`, `e6out`, `e7`, `e8`, `e9`) as stored; the scripts that wrote those are `wild/e*_analyze.py`, `wild/e9_build.py` and
`wild/letter_rescore.py`, and their inputs are in the archive. Then it regenerates the macros, the tables and the ten figures, and
typesets `paper/main.pdf` when `pdflatex` is installed. The included `paper/paper.pdf` is the arXiv v2 PDF.
[The reproduction notes](release/REPRODUCIBILITY.md) give the environment and what a fresh rebuild reproduced.

`python3 code/paper_prop1.py` on its own checks Proposition 1 in exact rational arithmetic
(standard library only; it also reads two runs' stored rollouts when `res/runs/` is present), and
`python3 paper/v2/theory/verify_gate.py --out paper/v2/theory/verify_gate.json` checks the run-level theorems.
`paper/rebuild_stats.sh` alone recomputes the crossover differences on GSM8K and MATH; `paper/code_rebuild.sh` does the code benchmark.

## Rerun training

The training runs used one A100 40 GB GPU each. Some shell plans group several runs or prepare data. Use [the run index](release/runs.jsonl) to locate a specific run. A plan expects two variables:
`D`, a local working directory holding `code/` and `data/`, and `C`, a storage root holding the label files, to which the plan
uploads its outputs (the original runs used Google Cloud Storage through `gcloud storage`). Environment: Python 3.10 with
`vllm==0.30.0`, `peft==0.21.2` and `accelerate` (`requirements.txt`).

Run names follow `<student>_<file>_<learner>`:

- students: `q15` Qwen2.5-1.5B-Instruct, `q3` Qwen2.5-3B-Instruct, `q7` Qwen2.5-7B-Instruct, `q14` Qwen2.5-14B-Instruct,
  `phi` Phi-4-mini-instruct; in the strong-teacher study, `q05` Qwen2.5-0.5B-Instruct and `smol` SmolLM2-1.7B-Instruct;
- files: `tQa`, `tQb` (teacher Qwen2.5-0.5B-Instruct on GSM8K and code, Qwen2.5-1.5B-Instruct on MATH), `tSa`, `tSb`
  (SmolLM2-1.7B-Instruct on GSM8K and code, Granite-3.1-8B-Instruct on MATH), `tCa`, `tCb` (Qwen2.5-Coder-7B-Instruct, code),
  `tPa`, `tPb` and `tGa`, `tGb` (Phi-4-mini-instruct and Granite-3.1-8B-Instruct, strong-teacher study on GSM8K), `gold` (all labels
  true), `dQa`, `dQb` (file `tQa` or `tQb` without its wrong rows), `pQ` and `pB` (placebos), `<file>.la10|df10|rd10.<student>`
  (the file after a reachable-first, disagreement-first or random audit of 10% of its rows);
- learners: `rs1`, `rs3`, `rs5` (rejection sampling rounds), `grpo2` (GRPO at the low rate: learning rate 3e-5, KL weight 0.04), `grpo2_lr1e-4b0` (GRPO at the high rate: learning rate 1e-4, no KL; `steps450`,
  `steps900` for longer runs; `s2`, `s3`, `s4` further seeds; `frac` partial credit on code), `dsftQ`, `dsftS`, `dsftC` (distillation of
  the teacher's reasoning), `sft` (fine-tuning on another model's reasoning), `rs1full`, `dsftfull` (full fine-tuning in place of LoRA).

Runs of the distill-then-RL study (Section 6 of the paper):

- `q15_<file>_dsftQfull[_s1|_s2]`: Qwen2.5-1.5B-Instruct distilled on the teacher's reasoning with every weight updated (seeds 0, 1, 2);
  `q15_<file>drop_dsftQfull_s2` is the same on the file without its wrong rows; `ms_snap_*` and the `snap_*.jsonl` files hold 16
  sampled answers per prompt;
- `ms_q15_<file>_dsftQfull[_s<k>]_true450[_s<k>]`: that student after 450 steps of RL on the true answers; `true900` runs 900 steps,
  `fullrl450` updates every weight, `teach450` rewards the file's own labels and `vote450` the group's plurality answer;
- `ms_q15_vote450` and `ms_q15_vote450_<file>_dsftQfull`: the plurality reward first, from the untrained model, then the distillation;
- `q15_untrained_redraw_s1`: a second draw of 16 samples from the untrained model.

## Stored outputs (artifacts.tar.gz)

| Path | What it holds |
|---|---|
| `data/` | GSM8K training and test problems, and the pool of checked GSM8K held-out variants |
| `labels/` | GSM8K label files (`lab_*.jsonl`), held-out variants with each teacher's answers (`heldout.jsonl`), distillation and other-model targets |
| `labels_strong/` | The same for the strong-teacher study on GSM8K |
| `out/students/<st>_train16.jsonl`, `out/strong_students/` | 16 answers of each untrained model per training problem (support) |
| `out/siblings/`, `out/teachers/` | Generation of the held-out variants and the teachers' eight samples per problem |
| `res/greedy0/` | The untrained models' greedy answers on the held-out variants |
| `res/runs/<run>/` | GSM8K runs: greedy answers on held-out variants (`eval_*_heldout.jsonl`), test and training problems; 16 sampled answers per prompt (`snap_*.jsonl`); row ids admitted by rejection sampling (`rs_r<k>.jsonl`) and, for the first round, the 16 sampled answers per training problem without their text (`samples_r1.jsonl.gz`); RL rollout answers and rewards per step (`grpo/samples.jsonl`); training logs |
| `math/`, `math2/`, `res/m2runs/` | The same for MATH |
| `code_bench/labels/`, `res/cruns/` | The same for the code benchmark (answers are behaviour signatures) |
| `wild/e1`, `e6out`, `e7`, `e8`, `e9`, `letters` | The public-checkpoint study: the drawn problems of the training file, each checkpoint's sampled answers and counts, the key checks and their summaries |

Not included: trained adapters and models, the replies admitted by rejection sampling, the text of RL rollouts, and the intermediate packets of the key checks.

## Licenses

Code: Apache License 2.0 (`LICENSE`). Data: CC BY 4.0 for the GSM8K and MATH material and for the public-checkpoint study's material,
and CC BY-NC 4.0 for the code-benchmark material derived from KodCode (`LICENSE-DATA.md`). `NOTICE.md` lists the upstream datasets
and the models whose outputs are included.
