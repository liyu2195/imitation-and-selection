# code benchmark, dropped-row arm for q15 (Claude for Liang, 5 Dec 2026): one round of rejection sampling on each label file with that
# half's wrong rows removed; runs one after another; each sub-plan skips itself when done.
for R in c_q15_dQa_rs1 c_q15_dQb_rs1 c_q15_dSa_rs1 c_q15_dSb_rs1; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
