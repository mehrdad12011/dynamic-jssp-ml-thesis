from pathlib import Path
import sys, json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT
sys.path.insert(0,str(ROOT/'src'))
import jssp_dynamic_v1 as jssp
D=pd.read_csv(ROOT/'data'/'dynamic_jssp_ml_dataset_benchmark_5rep_v4.csv')
scenarios=D[['arrival_min','arrival_max','due_date_factor']].drop_duplicates().sort_values(['arrival_min','due_date_factor']).reset_index(drop=True)
outp=ROOT/'results'/'fullrollout_fixed_rules_v1.csv'
rows=[]
for fi,s in scenarios.iterrows():
    mask=(D.arrival_min==s.arrival_min)&(D.arrival_max==s.arrival_max)&(D.due_date_factor==s.due_date_factor)
    te=D.loc[mask]
    for instance_id,g in te.groupby('instance_id',sort=True):
        r=g.iloc[0]
        problem=jssp.generate_dynamic_problem(num_jobs=int(r.num_jobs),num_machines=int(r.num_machines),seed=int(r.instance_seed),interarrival_min=int(r.arrival_min),interarrival_max=int(r.arrival_max),due_date_factor=float(r.due_date_factor))
        scenario=f'A{int(s.arrival_min)}-{int(s.arrival_max)}_D{float(s.due_date_factor):.1f}'
        for rule in jssp.RULES:
            result=jssp.schedule_dynamic_jobs(problem,rule); jssp.validate_dynamic_schedule(problem,result)
            rows.append({'scenario':scenario,'instance_id':instance_id,'instance_seed':int(r.instance_seed),'policy':rule,**{m:result[m] for m in ['makespan','mean_tardiness','tardy_percentage','mean_flow_time']}})
    pd.DataFrame(rows).to_csv(outp,index=False)
    print(f'completed {fi+1}/12 {scenario}; schedules={len(rows)}',flush=True)
print('DONE')
