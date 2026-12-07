#!/bin/bash
# Code benchmark: every pooled analysis behind the code paragraph of the main text and its appendix (Claude for Liang Yue, 6 Dec 2026). CPU only; reads the stored
# evaluations and rollout logs under res/cruns and the label files under code_bench/labels. Run from the repository root:
#   bash paper/code_rebuild.sh
# A learner enters an analysis with the student-teacher pairs whose two crossover runs are both stored.
set -e
R="python3 code/paper_reward.py"
$R --students q15,q3,phi,q7 --learners 'rs1:rs1,dsft:dsft{T}' --out paper/res/code_cells_phaseA.json > /tmp/cr_phaseA.log   # one round, distillation
$R --students q15,q3 --learners rs3:rs3 --out paper/res/code_reward_rs3.json > /tmp/cr_rs3.log                               # three rounds
$R --students q15,q3 --learners rl_exact:grpo2_lr1e-4b0,rl_frac:grpo2_lr1e-4b0frac --out paper/res/code_reward.json > /tmp/cr_rl.log        # RL, 150 steps, both rewards
$R --students q15,q3 --eval mid --learners rl_exact:grpo2_lr1e-4b0,rl_frac:grpo2_lr1e-4b0frac --out paper/res/code_reward_mid.json > /tmp/cr_rlmid.log   # the same runs at step 100
if ls res/cruns/q15_tQa_grpo2_lr1e-4b0steps450/eval_end_heldout.jsonl > /dev/null 2>&1; then   # RL continued to 450 steps (Qwen2.5-1.5B)
  $R --students q15 --learners rl_exact_450:grpo2_lr1e-4b0steps450,rl_frac_450:grpo2_lr1e-4b0fracsteps450 --out paper/res/code_reward_450.json > /tmp/cr_rl450.log
fi
S="python3 code/paper_strong.py --students q15,q3 --learners rs1,dsftC,grpo2_lr1e-4b0"                                       # the strong coder teacher
$S --out paper/res/code_strong.json > /tmp/cr_strong.log
$S --items not_parent_true --out paper/res/code_strong_npt.json > /tmp/cr_strong_npt.log
python3 code/paper_rollout_placebo.py --out paper/res/code_rollout_placebo.json > /tmp/cr_placebo.log                                  # selection check for the rollout split
bash paper/code_stats.sh > /tmp/cr_stats.log 2>&1 || echo "code_stats.sh: see /tmp/cr_stats.log"
echo "code analyses written to paper/res/"
