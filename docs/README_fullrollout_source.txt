Dynamic JSSP — Final online comparison of RF against all fixed dispatching rules
Version: 1.0
Date: 2026-11-21

Purpose
This stage consolidates the already completed 12-fold Leave-One-Scenario-Out (LOSO) online evaluation of the Random Forest policy and adds a fair same-instance comparison against all five fixed dispatching rules: FIFO, SPT, EDD, CR, and SLACK.

Experimental design
- Benchmark: dynamic_jssp_ml_dataset_benchmark_5rep_v4.csv from the previously supplied scenario_holdout_v7 bundle.
- 12 scenario settings; 5 independently seeded instances per scenario; 60 independent test instances in total.
- For each LOSO fold, one complete scenario (5 seeds) is held out. The RF model is trained on the other 11 scenarios (55 seeds), then run online on the 5 held-out instances.
- RF settings: RandomForestClassifier, 150 trees, class_weight='balanced_subsample', min_samples_leaf=2, random_state=1405; 57 decision-time features.
- RF online results are reused unchanged from scenario_holdout_online_by_instance.csv in the v7 bundle. That earlier evaluator validates every RF schedule.
- The five fixed rules were newly executed on the exact same 60 test instances. All 300 schedules passed jssp.validate_dynamic_schedule.
- Reproducibility check: regenerated SPT results match the v7 SPT results exactly on all four reported metrics (maximum absolute difference = 0).

Mean results
Policy, mean tardiness, tardy-job percentage, makespan, mean flow time
RF_LOSO: 21.0675, 80.5000, 159.7500, 59.4583
SPT:     21.6250, 80.2500, 158.9333, 59.8650
EDD:     22.2792, 80.5833, 167.9667, 60.6817
CR:      22.7200, 89.0833, 167.6167, 61.7858
SLACK:   25.3533, 85.6667, 163.0333, 64.1083
FIFO:    28.9108, 87.0833, 156.3500, 67.6083

Interpretation
- SPT is the strongest fixed baseline on mean tardiness, tardy-job percentage, and mean flow time. FIFO has the lowest mean makespan among fixed rules.
- RF has lower mean tardiness than SPT by 0.5575 time units (about 2.58%) and lower mean flow time by 0.4067, but slightly worse tardy percentage (+0.25 percentage points) and makespan (+0.8167).
- For RF vs SPT, paired Wilcoxon p-values are: mean tardiness 0.03622, tardy percentage 0.78798, makespan 0.66655, mean flow time 0.17065. After Holm correction across the 20 comparisons (5 baselines x 4 metrics), RF vs SPT mean-tardiness p becomes 0.18112. It is not statistically significant.
- For RF-SPT mean tardiness, the 95% stratified bootstrap interval (resampling five seeds within each of the 12 fixed scenarios) is [-1.0208, -0.0275], narrowly below zero. The ordinary instance bootstrap interval [-1.1184, 0.0383] and the scenario-cluster bootstrap sensitivity interval [-1.2484, 0.0592] include zero. The other three metric intervals include zero under all three bootstrap schemes.
- RF performs significantly better than several weaker fixed rules on selected metrics after Holm correction, but that does not demonstrate an advantage over the strongest fixed baseline SPT.
- No claim of statistically significant overall superiority of RF is justified. The evidence supports a modest, exploratory reduction in mean tardiness relative to SPT, with trade-offs on other metrics.

Statistical notes
- Paired comparisons use the same 60 instances for each policy.
- Wilcoxon signed-rank tests are two-sided. Holm correction is applied across all 20 pairwise metric comparisons.
- Bootstrap uncertainty is reported using (i) ordinary paired resampling of 60 instances, (ii) stratified resampling of five seeds within each of the 12 fixed scenarios, and (iii) scenario-cluster resampling of 12 scenarios. The stratified interval conditions on the benchmark scenario grid; the scenario-cluster interval asks about generalization across scenario settings and is a sensitivity analysis with only 12 clusters. The inference is therefore mixed and must not be reduced to a blanket superiority claim.
- Scenario-wise summaries are descriptive; only five independent seeds are available per scenario.

Files
- fullrollout_fixed_rules_v1.csv: 300 newly generated fixed-rule schedules.
- fullrollout_online_rf_loso_v1.csv: 60 RF online results reused from the v7 audit.
- fullrollout_online_allrules_combined_v1.csv: all 360 policy-instance records.
- fullrollout_online_allrules_summary_v1.csv: policy means and standard deviations.
- fullrollout_online_allrules_tests_v1.csv: 20 paired tests and Holm-adjusted p-values.
- fullrollout_online_allrules_bootstrap_v1.csv: paired bootstrap confidence intervals.
- fullrollout_online_rf_vs_spt_by_scenario_v1.csv: descriptive per-scenario RF-SPT differences.
- fullrollout_online_allrules_metadata_v1.json: provenance, design, and validation notes.
- fullrollout_fixed_rules_v1.py and analyze_fullrollout_online_allrules_v1.py: scripts used for generation and analysis.

Reproduction
1. Use the portable scripts in the repository root; required simulator modules and benchmark dataset are provided in src/ and data/.
2. Run fullrollout_fixed_rules_v1.py to regenerate the 300 fixed-rule schedules.
3. Run scripts/analyze_fullrollout_online_allrules_v1.py after the previous scripts have generated their outputs under results/.

Scope
This is the final comparative evaluation of the existing full-rollout RF model. It does not retrain the model, change the approved thesis title, or introduce the H=5 policy-aligned target as a replacement. The H=5 work remains a methodological diagnostic documented in reference version 14.
