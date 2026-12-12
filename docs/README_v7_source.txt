Dynamic JSSP ML - Scenario holdout audit (v7)
Date: 2026-11-20

Purpose
This bundle extends v6 with leave-one-scenario-out (LOSO) evaluation. It does not replace prior data or models.

Classification LOSO
- 12 folds, each holding out one (arrival_min, arrival_max, due_date_factor) scenario.
- Each held-out scenario has 5 independent seeds and 525 rows; the other 11 scenarios (55 seeds) are used for training.
- Random Forest: 150 trees, class_weight=balanced_subsample, min_samples_leaf=2, random_state=1405.
- Pooled accuracy 0.4895; pooled balanced accuracy 0.4105; pooled macro-F1 0.4176.
- Mean fold balanced accuracy 0.4171 (SD 0.0776). Mean fold accuracy 0.4895.
- Mean fold majority-class accuracy 0.4187.

Online LOSO
- One RF model trained per held-out scenario, then applied to the 5 complete instances in that scenario.
- 60 held-out instances total; SPT is evaluated on the same instances.
- RF_LOSO means: mean tardiness 21.0675; tardy percentage 80.50; makespan 159.75; mean flow time 59.4583.
- SPT means: mean tardiness 21.6250; tardy percentage 80.25; makespan 158.9333; mean flow time 59.8650.
- RF has lower raw mean tardiness (33/60 instances) and flow time (33/60), but worse mean makespan and marginally worse tardy percentage.
- Paired Wilcoxon p for mean tardiness = 0.0362, but Holm-adjusted p across four metrics = 0.1449. No metric is significant after correction.

Interpretation and limits
LOSO shows that RF can transfer across the 12 discrete scenario settings without collapsing, but does not establish robust superiority over SPT. The apparent mean-tardiness improvement is exploratory and not statistically significant after multiple-comparison correction. Five seeds per scenario are still limited. Fixed-rule full-rollout labels remain mismatched with the sequential RF policy. State-distribution audit and target-policy-aligned labels remain future work.

Files
- scenario_holdout_eval.py / scenario_holdout_online.py: reproducible scripts.
- scenario_holdout_per_scenario.csv / predictions.csv / summary.json: classification results.
- scenario_holdout_online_by_instance.csv / by_scenario.csv / summary.csv / wilcoxon.csv: complete-schedule evaluation.
- dynamic_jssp_ml_dataset_benchmark_5rep_v4.csv: source dataset, unchanged from v6.
- README_v7.txt: this summary.
