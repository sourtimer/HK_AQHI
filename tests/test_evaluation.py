import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'part5'))
import evaluation as e


def grid():
    n=220
    return pd.DataFrame({'AQHI':np.arange(n,dtype=float)%9+1,
                         'AQHI_raw':['2']*n,'Is_substituted':[False]*n,
                         'Time_Index':range(n)})


def test_sensitivity_rebuilds_features_without_current_or_future_target():
    d=grid(); d.loc[180,['AQHI','AQHI_raw']]=[11,'10+']
    s=e.scenario_data(d,'code10')
    assert s.loc[180,'AQHI']==10
    assert s.loc[181,'Lag_1']==10
    assert s.loc[204,'Lag_24']==10
    assert s.loc[181,'Rolling_Mean_24']==pytest.approx(s.AQHI.iloc[157:181].mean())
    altered=d.copy(); altered.loc[181:,'AQHI']=99
    t=e.scenario_data(altered,'main')
    b=e.scenario_data(d,'main')
    assert b.loc[181,e.HISTORY].tolist()==t.loc[181,e.HISTORY].tolist()


def test_missing_values_keep_hour_positions():
    d=grid(); d.loc[180,'AQHI']=np.nan
    s=e.scenario_data(d,'main')
    assert len(s)==len(d)
    assert np.isnan(s.loc[181,'Lag_1'])
    assert np.isnan(s.loc[204,'Lag_24'])
    assert np.isnan(s.loc[204,'Rolling_Mean_24'])
    assert s.loc[205,'Rolling_Mean_24']==pytest.approx(d.AQHI.iloc[181:205].mean())


def test_star_history_and_target_are_distinct():
    d=grid(); d.loc[180,'Is_substituted']=True
    target=e.scenario_data(d,'no_star_target')
    strict=e.scenario_data(d,'no_star_history')
    assert not target.loc[180,'Eligible']
    assert target.loc[181,'Eligible']
    assert not strict.loc[181,'Eligible']
    assert not strict.loc[204,'Eligible']
    assert strict.loc[205,'Eligible']


def test_metrics_known_values():
    m=e.metrics(np.array([1,2,3]),np.array([1,4,2]))
    assert m['MAE']==1
    assert m['RMSE']==pytest.approx(np.sqrt(5/3))


def test_external_predictions_reject_missing_duplicate_and_wrong_truth():
    truth=pd.DataFrame({'Time_Index':[8760,8761], 'AQHI':[2.,3.]})
    valid=pd.DataFrame({'Time_Index':[8761,8760],'Model':['M','M'],'y_pred':[2.,2.]})
    scored=e.score_external(truth,valid)
    assert scored.iloc[0]['N']==2
    assert scored.iloc[0]['MAE']==0.5
    with pytest.raises(ValueError): e.score_external(truth,valid.iloc[:1])
    with pytest.raises(ValueError): e.score_external(truth,pd.concat([valid,valid.iloc[:1]]))
    with pytest.raises(ValueError): e.score_external(truth,valid.assign(y_true=9))
    with pytest.raises(ValueError): e.score_external(truth,valid.assign(y_pred=np.inf))


def test_calendar_derivation_preserves_public_fields():
    from run_team_evaluation import features
    d=pd.DataFrame({'Hour':[1,24],'Month':[1,12]})
    result=features(d)
    assert result.Hour.tolist()==[1,24]
    assert result.Hour_Position.tolist()==[0,23]
    np.testing.assert_allclose(result.Month_sin,np.sin(2*np.pi*d.Month/12))
    assert list(d.columns)==['Hour','Month']


def test_primary_inputs_and_team_model_manifests():
    from run_team_evaluation import inputs,load_models,features,predictions,p2
    d=inputs(); s=features(e.scenario_data(d,'main'))
    train=s[s.Dataset_Split.eq('Development')&s.Eligible]
    test=s[s.Dataset_Split.eq('Test')&s.Eligible]
    assert len(train)==8486 and len(test)==1450
    models,specs,notes=load_models()
    assert len(models)==8
    pred=predictions(models,p2.fit_models(train),test)
    assert pred.shape==(1450,11)
    assert np.isfinite(pred.to_numpy()).all()
