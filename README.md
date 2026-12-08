# Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own

[![arXiv:2612.11691](https://img.shields.io/badge/arXiv-2612.11691-B31B1B)](https://arxiv.org/abs/2612.11691)
[![HF Paper](https://img.shields.io/badge/HF-Paper-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/papers/2612.11691)
[![Release arXiv v1](https://img.shields.io/badge/Release-arXiv_v1-22685B)](https://github.com/liyu2195/imitation-and-selection/releases/tag/arxiv-v1)

![Distillation pulls with weight 1 − p, while rejection sampling and GRPO have zero weight at p = 0. With a 10% audit budget on GSM8K, reachable-first auditing removed 79% of excess wrong answers on training items after one rejection-sampling round, versus 21% for disagreement-first auditing.](paper/figs/mechanism-and-audit.svg)

Code, run plans and stored outputs for the paper by Liang Yue, Lekai Chen, Eric A. Vance, Alvaro Velasquez and Ashutosh Trivedi
(University of Colorado Boulder).

A teacher's wrong label is *reachable* for a student when the untrained student gives it in at least one of 16 tries, and *alien*
otherwise. Training on the student's own samples (rejection sampling, GRPO) keeps reachable mistakes that training on a mostly-true
file would otherwise remove, and moves alien ones only once a sample gives them; distilling the teacher's reasoning plants both. The
paper measures this with a crossover design: each teacher's wrong labels are split at random into two halves, every student is trained
once on a file that keeps half A wrong and once on a file that keeps half B wrong, and both students are tested on new versions
(siblings) of the training problems. Three benchmarks: GSM8K, MATH and single-function Python problems from KodCode.

## Data for arXiv v1

The data archive contains **537 completed run directories**. Appendix G reports 365 for GSM8K, 73 for MATH and 99 for code. The 391 runs with recorded training time account for 655.2 hours. Every run has a unique archive path and an entry in the run index. Preparation jobs, paper tables and figure sources are documented separately.

[Hugging Face dataset](https://huggingface.co/datasets/liyu2195/imitation-and-selection) · [Download artifacts.tar.gz](https://github.com/liyu2195/imitation-and-selection/releases/download/arxiv-v1/artifacts.tar.gz) · [Run index](release/runs.jsonl) · [Reproduction notes](release/REPRODUCIBILITY.md)

## Contents

| Path | What it holds |
|---|---|
| `code/` | Data preparation, sampling (vLLM), rejection sampling, GRPO, fine-tuning (LoRA or full), and every analysis |
| `code_bench/` | Builders of the code benchmark: problem pool, signatures, label files, siblings |
| `plans/runs/` | Run plans, batch launchers and preparation jobs. The run index identifies a matching plan and line for each stored run |
| `plans/generators/` | The scripts that wrote those plans |
| `paper/` | LaTeX sources, figures, the pooled analyses (`paper/res/*.json`) and the scripts that turn them into the paper |
| `artifacts.tar.gz` (release asset) | Label files, the untrained students' tries, siblings, teacher samples, and every run's stored outputs |

Every number in the paper is a macro in `paper/nums.tex`, written by `paper/gen_nums.py` from `paper/res/*.json`;
`paper/provenance.json` gives each macro's source file, key and computation. Tables come from `paper/gen_tables.py` and figures from
`paper/make_figs.py`.

## Rebuild every number

From the repository root, place the arXiv v1 release asset beside this README and use Python 3.12 for the CPU analysis.

```bash
tar xzf artifacts.tar.gz
python3 code/verify_release.py --root .
python3 -m pip install numpy matplotlib==3.11.2
bash paper/rebuild_all.sh
```

The reproduction notes give the plotting environment for matching the published layout of Figure 6. A local TeX installation with `latexmk` also typesets the manuscript. The included `paper/paper.pdf` is the official arXiv v1 PDF.

This runs on a CPU and needs no model. `python3 code/paper_prop1.py` on its own checks Proposition 1 in exact rational arithmetic
(standard library only; it also reads two runs' stored rollouts when `res/runs/` is present). `paper/rebuild_stats.sh` alone recomputes the crossover differences, inheritance and correction
on GSM8K and MATH; `paper/code_rebuild.sh` does the code benchmark.
`python3 code/paper_strong_gsm.py --out paper/res/gsm_strong_t1.json` recomputes the stronger-teacher study on GSM8K (Appendix D).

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

## Stored outputs (artifacts.tar.gz)

| Path | What it holds |
|---|---|
| `data/` | GSM8K training and test problems, and the pool of checked GSM8K siblings |
| `labels/` | GSM8K label files (`lab_*.jsonl`), siblings with each teacher's answers (`heldout.jsonl`), distillation and other-model targets |
| `labels_strong/` | The same for the strong-teacher study on GSM8K |
| `out/students/<st>_train16.jsonl`, `out/strong_students/` | 16 untrained answers per training problem (reachability) |
| `out/siblings/`, `out/teachers/` | Sibling generation and the teachers' eight samples per problem |
| `res/greedy0/` | The untrained students' greedy answers on the siblings (baseline for inheritance and correction) |
| `res/runs/<run>/` | GSM8K runs: greedy answers on siblings (`eval_end_heldout.jsonl`), test and training problems; row ids admitted by rejection sampling (`rs_r<k>.jsonl`); RL rollout answers and rewards per step (`grpo/samples.jsonl`); training logs |
| `math/`, `math2/`, `res/m2runs/` | The same for MATH |
| `code_bench/labels/`, `res/cruns/` | The same for the code benchmark (answers are behaviour signatures) |

Not included: trained adapters, the replies admitted by rejection sampling, and the text of RL rollouts.

## Licenses

Code: Apache License 2.0 (`LICENSE`). Data: CC BY 4.0 for the GSM8K and MATH material and CC BY-NC 4.0 for the code-benchmark material
derived from KodCode (`LICENSE-DATA.md`). `NOTICE.md` lists the upstream datasets and the models whose outputs are included.
