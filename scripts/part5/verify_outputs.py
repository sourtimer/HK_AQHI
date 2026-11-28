from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
p=pd.read_csv(ROOT/'results/part5/team_test_predictions.csv');m=pd.read_csv(ROOT/'results/part5/test_metrics.csv')
assert len(m)==44
for r in m.itertuples():
 x=p[p.Scenario.eq(r.Scenario)&p.Model.eq(r.Model)];err=x.Predicted-x.Actual
 assert len(x)==r.N and x.Time_Index.nunique()==r.N
 np.testing.assert_allclose([abs(err).mean(),np.sqrt((err**2).mean()),err.mean()],[r.MAE,r.RMSE,r.Bias],atol=1e-12)
for scenario,x in p.groupby('Scenario'):
 keys=[set(g.Time_Index) for _,g in x.groupby('Model')]
 assert all(k==keys[0] for k in keys)
 assert len(keys)==11
f=json.loads((ROOT/'results/part5/frozen_team_manifest.json').read_text())
for name,h in f['input_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
assert pd.read_csv(ROOT/'results/part5/team_cv_metrics.csv').CV_N.eq(2880).all()
print('PASS: 44 metric groups, common support for 11 models per scenario, 2880 CV rows/model, immutable inputs and model hashes.')
