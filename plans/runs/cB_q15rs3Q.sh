# code benchmark phase B, q15, three rounds, Qwen2.5-0.5B's files and the all-true file (Claude for Liang, 5 Dec 2026): runs one after another; each sub-plan skips itself when its
# RUN.done exists and uploads its own outputs.
for R in c_q15_tQa_rs3 c_q15_tQb_rs3 c_q15_gold_rs3; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
