# distillation audits of phi on file tQa: reachable-first, disagreement-first and random 10% audits, one after another
# (Claude for Liang, 5 Dec 2026). Each sub-plan skips itself when its RUN.done exists and uploads its own outputs.
for R in phi_tQa.la10.phi_dsftQ phi_tQa.df10.phi_dsftQ phi_tQa.rd10.phi_dsftQ; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
