# code benchmark, dropped-row arm for q3 (Claude for Liang, 5 Dec 2026): one round of rejection sampling on each label file with that
# half's wrong rows removed; runs one after another; each sub-plan skips itself when done.
for R in c_q3_dQa_rs1 c_q3_dQb_rs1 c_q3_dSa_rs1 c_q3_dSb_rs1; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
