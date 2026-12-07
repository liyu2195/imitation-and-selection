# code benchmark smoke test (Claude for Liang, 5 Dec 2026): one real RS1 run and one real distillation run of Qwen2.5-1.5B on file tQa,
# then a 6-step strong-GRPO run, to check the code task end to end (signature answers in sampling, filtering, fine-tuning and RL rewards)
# before the learner sweep. Each sub-plan skips itself when its RUN.done exists and uploads its own outputs.
for R in c_q15_tQa_rs1 c_q15_tQa_dsftQ c_q15_tQa_grpo2_lr1e-4b0_smoke; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
