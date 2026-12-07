# code benchmark, strong coder teacher, q15 on file tCb (Claude for Liang, 5 Dec 2026): one round of rejection sampling, then
# distillation of the teacher's programs; runs one after another; each sub-plan skips itself when its RUN.done exists.
for R in c_q15_tCb_rs1 c_q15_tCb_dsftC; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
