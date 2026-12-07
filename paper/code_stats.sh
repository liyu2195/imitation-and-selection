#!/bin/bash
# Code benchmark, phase A: every pooled analysis named in forecasts/code_phaseA_analysis_plan_2026-12-05.md (Claude for Liang Yue, 5 Dec 2026).
# Primary: teacher-error siblings (>= 4 of 8 votes) whose wrong signature is not the parent's true behaviour ("ignored-the-edit" items
# excluded). Beside it: all items, the same-bug and other-bug strata, the ignored-the-edit items alone, and >= 3 votes.
# Run from the repository root: bash paper/code_stats.sh
set -e
S="python3 code/paper_stats.py --B 1000 --untrained greedy --bench code --heldout heldout_t.jsonl --specs paper/specs/code_main.json"
$S --items not_parent_true --out paper/res/code_main.json > /tmp/cs_main.log
$S --items all --out paper/res/code_all.json > /tmp/cs_all.log
$S --items same_bug --out paper/res/code_same_bug.json > /tmp/cs_same.log
$S --items other_bug --out paper/res/code_other_bug.json > /tmp/cs_other.log
$S --items parent_true --out paper/res/code_parent_true.json > /tmp/cs_ptrue.log
$S --items not_parent_true --min_votes 3 --out paper/res/code_main_v3.json > /tmp/cs_v3.log
for f in main all same other ptrue v3; do echo "== $f"; cut -c1-250 /tmp/cs_$f.log; done
