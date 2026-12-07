# code benchmark phase A, tail of the Qwen2.5-7B rejection-sampling group, in reverse order on a second machine (Claude for Liang,
# 5 Dec 2026); a run claimed here is skipped by the first machine. Waits for the shared round-1 samples.
export WAITSHARED=1
for R in c_q7_tSb_rs1 c_q7_tSa_rs1; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
