"""Descriptive paired circular moving-day-block intervals, fixed model comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
p=pd.read_csv(ROOT/'results/part5/team_test_predictions.csv')
w=p[p.Scenario.eq('main')].pivot(index=['Date','Time_Index','Actual'],columns='Model',values='Predicted').reset_index()
pairs=[('OLS (history + calendar)','Persistence'),('Spline (history + hour)','OLS (history + calendar)'),
       ('Spline (history + all calendar)','OLS (history + calendar)'),('OLS (history + calendar)','OLS (history)'),
       ('Lasso F4_History_All','OLS (history + calendar)')]
rows=[]
for a,b in pairs:
 x=w.copy()
 for c,name in [('A',a),('B',b)]:x[c]=abs(x[name]-x.Actual);x['S'+c]=(x[name]-x.Actual)**2
 daily=x.groupby('Date').agg(N=('Time_Index','size'),A=('A','sum'),B=('B','sum'),SA=('SA','sum'),SB=('SB','sum')).to_numpy()
 for length in [1,7]:
  rng=np.random.default_rng(61097102);n=len(daily)
  starts=rng.integers(0,n,size=(2000,int(np.ceil(n/length))))
  ix=((starts[:,:,None]+np.arange(length))%n).reshape(2000,-1)[:,:n]
  sums=daily[ix].sum(axis=1)
  for metric,delta,point in [('MAE',(sums[:,1]-sums[:,2])/sums[:,0],(x.A-x.B).mean()),
    ('RMSE',np.sqrt(sums[:,3]/sums[:,0])-np.sqrt(sums[:,4]/sums[:,0]),np.sqrt(x.SA.mean())-np.sqrt(x.SB.mean()))]:
   lo,hi=np.quantile(delta,[.025,.975]);rows.append({'Model_A':a,'Model_B':b,'Metric':metric,'Day_block_length':length,'Delta_A_minus_B':point,'CI_low':lo,'CI_high':hi,'Replicates':2000})
pd.DataFrame(rows).to_csv(ROOT/'results/part5/paired_block_uncertainty.csv',index=False)
print('Saved 1-day and 7-day paired block intervals')
