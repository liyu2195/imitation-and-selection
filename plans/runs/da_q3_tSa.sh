# distillation audits of q3 on file tSa: reachable-first, disagreement-first and random 10% audits, one after another
# (Claude for Liang, 5 Dec 2026). Each sub-plan skips itself when its RUN.done exists and uploads its own outputs.
for R in q3_tSa.la10.q3_dsftS q3_tSa.df10.q3_dsftS q3_tSa.rd10.q3_dsftS; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
