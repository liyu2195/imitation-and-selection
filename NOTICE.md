# Notices

Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own
Copyright 2026 Liang Yue, Lekai Chen, Eric A. Vance, Alvaro Velasquez and Ashutosh Trivedi.

## Licenses of this release

| What | Where | License |
|---|---|---|
| Code and scripts | `code/`, `code_bench/*.py`, `plans/`, `paper/*.py`, `paper/*.sh` | Apache License 2.0 (`LICENSE`) |
| GSM8K and MATH material: label files, siblings, teachers' and students' samples, stored run outputs, pooled analyses | `data/`, `labels/`, `labels_strong/`, `out/`, `math/`, `math2/`, `res/runs/`, `res/m2runs/`, `res/greedy0/`, `paper/res/gsm_*.json`, `paper/res/m2_*.json` | CC BY 4.0 (`LICENSE-DATA.md`), subject to the upstream licenses below |
| Code-benchmark material derived from KodCode: label files, siblings, students' samples, stored run outputs, pooled analyses | `code_bench/labels/`, `res/cruns/`, `paper/res/code_*.json` | CC BY-NC 4.0 (`LICENSE-DATA.md`), as KodCode |

The paper's text and figures (`paper/*.tex`, `paper/figs/`, `paper/paper.pdf`) are not covered by these licenses; see the paper's arXiv listing.

## Upstream datasets

- **GSM8K** (Cobbe et al., 2021) and **MATH** (Hendrycks et al., 2021) are released by their authors under the MIT License. The training
  and test problems in `data/`, `math/` and `math2/` come from them.
- **KodCode-V1** (Xu et al., 2025) is released by its authors under CC BY-NC 4.0. The code-benchmark problems, probe calls and reference
  solutions in `code_bench/labels/` come from it, and the siblings there are edited versions of its problems.

## Model outputs

The stored outputs include text and answers produced by the models below: teachers' labels and replies, siblings (new versions of
training problems) and their checks, other-model reasoning targets, and the students' answers. They remain subject to the license of
the model that produced them; see each model card on Hugging Face.

- Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct,
  Qwen2.5-Coder-7B-Instruct (Qwen)
- SmolLM2-1.7B-Instruct (Hugging Face)
- Granite-3.1-8B-Instruct (IBM)
- Phi-4-mini-instruct (Microsoft)
- Llama-3.1-8B-Instruct (Meta), DeepSeek-R1-Distill-Llama-8B (DeepSeek), OpenMath2-Llama3.1-8B (NVIDIA): the MATH siblings were
  written and checked with these models, and Llama-3.1-8B-Instruct wrote the code siblings. Built with Llama.
- DeepSeek-Coder-6.7B-Instruct (DeepSeek): checked the code siblings.
- 01-ai/Yi-1.5-9B-Chat (01.AI): its sampled answers contributed to the MATH problem pool used to generate variants. The two crossover teachers for MATH are Qwen2.5-1.5B-Instruct and Granite-3.1-8B-Instruct.
