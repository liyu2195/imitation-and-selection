# code benchmark, all-true twins of the strong-teacher arm for q15 (Claude for Liang, 6 Dec 2026): evaluations, then distillation
for R in cevalC_q15 c_q15_gold_dsftC; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
