# code benchmark, all-true twins of the strong-teacher arm for q3 (Claude for Liang, 6 Dec 2026): evaluations, then distillation
for R in cevalC_q3 c_q3_gold_dsftC; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
