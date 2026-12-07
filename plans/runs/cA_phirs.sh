# code benchmark phase A, group phirs (Claude for Liang, 5 Dec 2026): runs one after another; round-1 samples are shared across
# files; each sub-plan skips itself when its RUN.done exists and uploads its own outputs.
for R in c_phi_tQa_rs1 c_phi_tQb_rs1 c_phi_tSa_rs1 c_phi_tSb_rs1; do
  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo "$R plan missing"
done
