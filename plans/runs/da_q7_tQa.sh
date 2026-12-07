# distillation audits of q7 on file tQa: reachable-first, disagreement-first and random 10% audits, one after another
# (Claude for Liang, 5 Dec 2026). Each sub-plan skips itself when its RUN.done exists and uploads its own outputs.
for R in q7_tQa.la10.q7_dsftQ q7_tQa.df10.q7_dsftQ q7_tQa.rd10.q7_dsftQ; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
