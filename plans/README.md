# Run plans for arXiv v2

[The run manifest](../release/runs.jsonl) contains one record per completed output directory. It lists 365 GSM8K, 73 MATH and 99 code runs of the randomized panel (`study` is `panel`) and 32 GSM8K runs of the distill-then-RL pipeline (`study` is `pipeline`). Each record gives the archived output `path`, a source `plan` and the one-based `plan_line` at which that shell script names the run. For the panel and for 27 pipeline runs, that line assigns the run ID and output directory. Four pipeline runs that update every weight are started by the launcher function of [e5a_fullrl.sh](runs/e5a_fullrl.sh), and the second draw of base-model samples is written by line 10 of [ms_fu_teach_tQa_s1.sh](runs/ms_fu_teach_tQa_s1.sh). The 537 panel records point to 506 distinct scripts and the 32 pipeline records to 21. Some scripts launch several runs. For example, both halves of a strong-teacher GSM8K comparison can appear in one script.

The [shell plans](runs/) of the panel also include ten alternative or continuation scripts for indexed runs, 33 scripts that dispatch groups of jobs, two scripts that add held-out evaluations to existing code runs, and 71 input-preparation or shared-baseline scripts. Version 2 adds eight scripts beside the indexed ones: the key-checker machines and the sampling queues of the public-checkpoint study (`wild_e1c.sh`, `wild_e1q.sh`, `wild_e6q.sh`, `wild_e7c.sh`, `wild_e7q.sh`, `wild_e8q.sh`, `wild_e8_base_finish.sh`, `wild_e8_dsr_finish.sh`). The count of 537 includes completed checkpoint-evaluation and sampling jobs when their own output directories carry a completion marker. A dispatcher can invoke a run more than once if work resumes. The manifest counts its output directory once.

The training plans use the original worker conventions. `$D` is the worker directory and `$C` is the experiment storage prefix. Model training uses GPUs. To verify the published statistics from archived outputs on CPU, use the [reproduction instructions](../README.md).

The [plan generators](generators/) produce families of shell plans. They expect a working directory containing the shell files under `plans/`. To inspect their output in a temporary directory, run the following from the repository root.

```bash
repo=$(pwd)
scratch=$(mktemp -d)
mkdir -p "$scratch/plans"
cp "$repo"/plans/runs/*.sh "$scratch/plans/"
(cd "$scratch" && python3 "$repo/plans/generators/v1_plans.py")
```

The concrete commands for the two GSM8K seed-2 continuations through step 900 are recorded in their individual plans. [File A](runs/q15_tQa_grpo2_lr1e-4b0s2steps900.sh) · [File B](runs/q15_tQb_grpo2_lr1e-4b0s2steps900.sh)
