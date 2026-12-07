# code benchmark phase B, q3, three rounds, the all-true file (Claude for Liang, 5 Dec 2026): runs one after another; each sub-plan skips itself when its
# RUN.done exists and uploads its own outputs.
for R in c_q3_gold_rs3; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
