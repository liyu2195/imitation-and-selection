# Run plans for arXiv v1

[The run manifest](../release/runs.jsonl) contains one record per completed output directory. It lists 365 GSM8K, 73 MATH and 99 code runs. Each record gives the archived output `path`, a source `plan` and the one-based `plan_line` at which that shell script assigns the run ID and output directory. The 537 records point to 506 distinct scripts. Some scripts launch several runs. For example, both halves of a strong-teacher GSM8K comparison can appear in one script.

The [shell plans](runs/) also include ten alternative or continuation scripts for indexed runs, 33 scripts that dispatch groups of jobs, two scripts that add held-out evaluations to existing code runs, and 71 input-preparation or shared-baseline scripts. The count of 537 includes completed checkpoint-evaluation and sampling jobs when their own output directories carry a completion marker. A dispatcher can invoke a run more than once if work resumes. The manifest counts its output directory once.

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
