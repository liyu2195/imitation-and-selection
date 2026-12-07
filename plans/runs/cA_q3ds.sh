# code benchmark phase A, group q3ds (Claude for Liang, 5 Dec 2026): runs one after another; round-1 samples are shared across
# files; each sub-plan skips itself when its RUN.done exists and uploads its own outputs.
for R in c_q3_tQa_dsftQ c_q3_tQb_dsftQ c_q3_tSa_dsftS c_q3_tSb_dsftS c_q3_gold_dsftQ c_q3_gold_dsftS; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
