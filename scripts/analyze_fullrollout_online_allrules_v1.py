from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT=Path(__file__).resolve().parents[1]
fixed=pd.read_csv(ROOT/'results'/'fullrollout_fixed_rules_v1.csv')
old=pd.read_csv(ROOT/'results'/'scenario_holdout_online_by_instance.csv')
rf=old[old.policy=='RF_LOSO'].copy()
metrics=['mean_tardiness','tardy_percentage','makespan','mean_flow_time']
policies=pd.concat([fixed,rf],ignore_index=True)
summary=policies.groupby('policy')[metrics].agg(['mean','std']).round(6)
summary.to_csv(ROOT/'results'/'fullrollout_online_allrules_summary_v1.csv')
# Verify that independently re-evaluated SPT matches the prior LOSO baseline exactly.
spt=fixed[fixed.policy=='SPT'].set_index('instance_id').sort_index()
old_spt=old[old.policy=='SPT'].set_index('instance_id').sort_index()
repro={m:float((spt[m]-old_spt[m]).abs().max()) for m in metrics}
# Pairwise comparisons RF against all five fixed rules; Holm adjustment across the 20 tests.
tests=[]; pvals=[]
for baseline in ['FIFO','SPT','EDD','CR','SLACK']:
    a=rf.set_index('instance_id').sort_index()
    b=fixed[fixed.policy==baseline].set_index('instance_id').sort_index()
    for metric in metrics:
        d=a[metric]-b[metric]
        stat,p=wilcoxon(a[metric],b[metric],alternative='two-sided',zero_method='wilcox',method='auto')
        tests.append({'baseline':baseline,'metric':metric,'RF_mean':a[metric].mean(),'baseline_mean':b[metric].mean(),
                      'mean_diff_RF_minus_baseline':d.mean(),'median_diff':d.median(),
                      'RF_better_instances':int((d<0).sum()),'RF_worse_instances':int((d>0).sum()),'ties':int((d==0).sum()),
                      'wilcoxon_statistic':float(stat),'p_value':float(p)})
        pvals.append(float(p))
order=np.argsort(pvals); adjusted=np.empty(len(pvals)); running=0.0
for rank,idx in enumerate(order):
    running=max(running,min(1.0,(len(pvals)-rank)*pvals[idx])); adjusted[idx]=running
for row,padj in zip(tests,adjusted): row['holm_adjusted_p_20_tests']=float(padj)
testdf=pd.DataFrame(tests)
testdf.to_csv(ROOT/'results'/'fullrollout_online_allrules_tests_v1.csv',index=False)
# Bootstrap CIs: (i) resampling 60 independent instances; (ii) sensitivity resampling 12 scenario clusters.
rng=np.random.default_rng(20261121)
boot=[]
for baseline in ['FIFO','SPT','EDD','CR','SLACK']:
    a=rf.set_index('instance_id').sort_index()
    b=fixed[fixed.policy==baseline].set_index('instance_id').sort_index()
    pair=a[['scenario']+metrics].join(b[metrics],lsuffix='_rf',rsuffix='_base')
    for metric in metrics:
        diff=pair[f'{metric}_rf'].to_numpy()-pair[f'{metric}_base'].to_numpy()
        inst_ix=rng.integers(0,len(diff),size=(10000,len(diff)))
        inst_vals=diff[inst_ix].mean(axis=1)
        scenario_ids=pair.scenario.unique()
        by_scenario={s:pair.loc[pair.scenario==s,f'{metric}_rf'].to_numpy()-pair.loc[pair.scenario==s,f'{metric}_base'].to_numpy() for s in scenario_ids}
        # Stratified bootstrap: retain the benchmark's fixed 12-scenario design and resample 5 seeds within each scenario.
        stratified_vals=[]
        for _ in range(10000):
            scenario_means=[rng.choice(by_scenario[s],size=len(by_scenario[s]),replace=True).mean() for s in scenario_ids]
            stratified_vals.append(np.mean(scenario_means))
        cluster_vals=[]
        for _ in range(10000):
            chosen=rng.choice(scenario_ids,size=len(scenario_ids),replace=True)
            cluster_vals.append(np.concatenate([by_scenario[s] for s in chosen]).mean())
        boot.append({'baseline':baseline,'metric':metric,'mean_difference':float(diff.mean()),
                     'instance_bootstrap_ci_low':float(np.quantile(inst_vals,.025)),
                     'instance_bootstrap_ci_high':float(np.quantile(inst_vals,.975)),
                     'stratified_bootstrap_ci_low':float(np.quantile(stratified_vals,.025)),
                     'stratified_bootstrap_ci_high':float(np.quantile(stratified_vals,.975)),
                     'scenario_cluster_bootstrap_ci_low':float(np.quantile(cluster_vals,.025)),
                     'scenario_cluster_bootstrap_ci_high':float(np.quantile(cluster_vals,.975))})
bootdf=pd.DataFrame(boot)
bootdf.to_csv(ROOT/'results'/'fullrollout_online_allrules_bootstrap_v1.csv',index=False)
# Scenario-level descriptive direction RF vs SPT.
a=rf.set_index('instance_id').sort_index(); b=spt
pair=a[['scenario']+metrics].join(b[metrics],lsuffix='_rf',rsuffix='_spt')
scenario_rows=[]
for sc,g in pair.groupby('scenario'):
    row={'scenario':sc,'n_instances':len(g)}
    for m in metrics: row[m+'_RF_minus_SPT']=float((g[m+'_rf']-g[m+'_spt']).mean())
    scenario_rows.append(row)
pd.DataFrame(scenario_rows).to_csv(ROOT/'results'/'fullrollout_online_rf_vs_spt_by_scenario_v1.csv',index=False)
meta={'dataset':'dynamic_jssp_ml_dataset_benchmark_5rep_v4.csv','independent_test_instances':int(fixed.instance_id.nunique()),
      'scenarios':int(fixed.scenario.nunique()),'fixed_rule_schedules':int(len(fixed)),
      'RF_schedules_reused_from':'scenario_holdout_online_by_instance.csv (v7; previously validated)',
      'fixed_rule_schedule_validation':'Every newly generated fixed-rule schedule passed validate_dynamic_schedule',
      'RF_model_and_split':'RandomForest 150 trees, class_weight=balanced_subsample, min_samples_leaf=2, random_state=1405; 12-fold LOSO by scenario, 55 training seeds and 5 test seeds per fold',
      'SPT_reproduction_max_abs_difference':repro,
      'multiple_testing':'Holm correction across 20 paired comparisons (5 fixed rules x 4 metrics)',
      'bootstrap':'10,000 paired instance bootstrap; 10,000 stratified bootstrap replicates resampling 5 seeds within each of 12 fixed scenarios; and 10,000 scenario-cluster bootstrap replicates as a sensitivity analysis for generalization across scenario settings'}
(ROOT/'results'/'fullrollout_online_allrules_metadata_v1.json').write_text(json.dumps(meta,indent=2))
print('MEANS\n',policies.groupby('policy')[metrics].mean().round(4).to_string())
print('\nRF vs all fixed rules\n',testdf.sort_values('holm_adjusted_p_20_tests')[['baseline','metric','mean_diff_RF_minus_baseline','RF_better_instances','RF_worse_instances','ties','p_value','holm_adjusted_p_20_tests']].round(5).to_string(index=False))
print('\nRF vs SPT bootstrap\n',bootdf[bootdf.baseline=='SPT'].round(4).to_string(index=False))
print('\nSPT reproduction',repro)
print('\nMETA',json.dumps(meta,indent=2))
