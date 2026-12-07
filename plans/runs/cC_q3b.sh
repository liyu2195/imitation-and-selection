# code benchmark, strong coder teacher, q3 on file tCb (Claude for Liang, 5 Dec 2026): distillation of the teacher's programs, then one round of
# rejection sampling (after the shared round-1 samples exist); runs one after another; each sub-plan skips itself when its RUN.done exists.
for R in c_q3_tCb_dsftC c_q3_tCb_rs1; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
