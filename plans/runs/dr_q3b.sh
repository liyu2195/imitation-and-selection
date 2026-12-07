# GSM8K dropped-row arm, group q3b (Claude for Liang, 5 Dec 2026): runs one after another; each sub-plan skips itself when done.
for R in q3_dQb_rs1 q3_dQb_rs3; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
