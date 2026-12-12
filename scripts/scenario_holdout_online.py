import sys, json, statistics, argparse
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT
sys.path.insert(0,str(ROOT/'src'))
import jssp_dynamic_v1 as jssp
import jssp_dynamic_ml_dataset_v4 as ml_data
from jssp_train_models_v3 import FEATURES
from jssp_evaluate_ml_policy_v3 import run_ml_policy

parser=argparse.ArgumentParser(); parser.add_argument('--start',type=int,default=0); parser.add_argument('--end',type=int,default=12); args=parser.parse_args()
D=pd.read_csv(ROOT/'data'/'dynamic_jssp_ml_dataset_benchmark_5rep_v4.csv')
scenarios=D[['arrival_min','arrival_max','due_date_factor']].drop_duplicates().sort_values(['arrival_min','due_date_factor'])
rows=[]
for fold_no, (_,s) in enumerate(scenarios.iloc[args.start:args.end].iterrows(), start=args.start+1):
    mask=(D.arrival_min==s.arrival_min)&(D.arrival_max==s.arrival_max)&(D.due_date_factor==s.due_date_factor)
    tr=D.loc[~mask]; te=D.loc[mask]
    model=RandomForestClassifier(n_estimators=150,random_state=1405,class_weight='balanced_subsample',min_samples_leaf=2,n_jobs=1)
    model.fit(tr[FEATURES].astype(float),tr.best_rule_mean_tardiness.astype(str))
    bundle={'model':model,'features':FEATURES}
    for instance_id, grp in te.groupby('instance_id',sort=True):
        r=grp.iloc[0]
        problem=jssp.generate_dynamic_problem(num_jobs=int(r.num_jobs),num_machines=int(r.num_machines),seed=int(r.instance_seed),interarrival_min=int(r.arrival_min),interarrival_max=int(r.arrival_max),due_date_factor=float(r.due_date_factor))
        problem['_context']={'arrival_min':int(r.arrival_min),'arrival_max':int(r.arrival_max),'due_date_factor':float(r.due_date_factor),'num_jobs':int(r.num_jobs),'num_machines':int(r.num_machines)}
        # Fixed dispatching-rule baselines
        for rule in ["SPT"]:
            result=jssp.schedule_dynamic_jobs(problem,rule); jssp.validate_dynamic_schedule(problem,result)
            rows.append({'scenario':f'A{int(s.arrival_min)}-{int(s.arrival_max)}_D{float(s.due_date_factor):.1f}','instance_id':instance_id,'instance_seed':int(r.instance_seed),'policy':rule,
                         'makespan':result['makespan'],'mean_tardiness':result['mean_tardiness'],'tardy_percentage':result['tardy_percentage'],'mean_flow_time':result['mean_flow_time']})
        result, choices=run_ml_policy(problem,bundle)
        rows.append({'scenario':f'A{int(s.arrival_min)}-{int(s.arrival_max)}_D{float(s.due_date_factor):.1f}','instance_id':instance_id,'instance_seed':int(r.instance_seed),'policy':'RF_LOSO',
                     'makespan':result['makespan'],'mean_tardiness':result['mean_tardiness'],'tardy_percentage':result['tardy_percentage'],'mean_flow_time':result['mean_flow_time'],'rule_choices':str(dict(choices))})
    checkpoint=ROOT/'results'/'scenario_holdout_online_checkpoint.csv'
    existing=pd.read_csv(checkpoint).to_dict('records') if checkpoint.exists() else []
    pd.DataFrame(existing+rows).drop_duplicates(['instance_id','policy']).to_csv(checkpoint,index=False)
    rows=[]
    print(f"Completed scenario {fold_no}/12: A{int(s.arrival_min)}-{int(s.arrival_max)} D{float(s.due_date_factor):.1f}",flush=True)

out=pd.read_csv(BASE/'scenario_holdout_online_checkpoint.csv')
out.to_csv(ROOT/'results'/'scenario_holdout_online_by_instance.csv',index=False)
metrics=['mean_tardiness','tardy_percentage','makespan','mean_flow_time']
summary=out.groupby('policy')[metrics].mean().round(6)
summary.to_csv(ROOT/'results'/'scenario_holdout_online_summary.csv')
# Paired RF-vs-each-fixed-rule tests, Holm-adjusted across 4 metrics per comparator.
tests=[]
for baseline in ["SPT"]:
    a=out[out.policy=='RF_LOSO'].set_index('instance_id')
    b=out[out.policy==baseline].set_index('instance_id')
    pvals=[]; temp=[]
    for m in metrics:
        aa=a[m].sort_index(); bb=b[m].sort_index(); diff=aa-bb
        try: st,p=wilcoxon(aa,bb,alternative='two-sided',zero_method='wilcox')
        except ValueError: st,p=np.nan,np.nan
        temp.append({'baseline':baseline,'metric':m,'RF_mean':aa.mean(),'baseline_mean':bb.mean(),'mean_difference_RF_minus_baseline':diff.mean(),'RF_better_instances':int((diff<0).sum()),'baseline_better_instances':int((diff>0).sum()),'ties':int((diff==0).sum()),'wilcoxon_stat':st,'p_value':p})
        pvals.append(p)
    valid=[(i,p) for i,p in enumerate(pvals) if np.isfinite(p)]
    order=sorted(valid,key=lambda x:x[1]); adj=[np.nan]*len(pvals); running=0
    for rank,(idx,p) in enumerate(order):
        running=max(running,min(1,(len(order)-rank)*p)); adj[idx]=running
    for i,row in enumerate(temp): row['holm_adjusted_p_within_baseline']=adj[i]
    tests.extend(temp)
pd.DataFrame(tests).to_csv(ROOT/'results'/'scenario_holdout_online_wilcoxon.csv',index=False)
# per-scenario metric summary
out.groupby(['scenario','policy'])[metrics].mean().reset_index().to_csv(ROOT/'results'/'scenario_holdout_online_by_scenario.csv',index=False)
print('\nSUMMARY\n',summary.to_string())
print('\nRF vs fixed rule tests\n',pd.DataFrame(tests).to_string(index=False))
