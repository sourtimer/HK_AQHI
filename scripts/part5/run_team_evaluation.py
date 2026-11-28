"""Part5 integration of delivered Part2/3/4 models. No test tuning."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplcache'))
import sys, json, hashlib, warnings, importlib.metadata
sys.path.insert(0,str(ROOT/'scripts/part2'))
import aqhi_baselines as p2
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
from sklearn.exceptions import InconsistentVersionWarning
from evaluation import HISTORY,SCENARIOS,scenario_data,metrics


def features(d):
    d=d.copy(); d['Hour_Position']=d.Hour-1
    d['Month_sin']=np.sin(2*np.pi*d.Month/12);d['Month_cos']=np.cos(2*np.pi*d.Month/12)
    return d


def inputs():
    d=pd.read_csv(ROOT/'data/processed/aqhi_model_full.csv',parse_dates=['Date'])
    assert len(d)==10248 and d.Station.eq('Central/Western').all()
    grid=pd.MultiIndex.from_product([pd.date_range('2025-07-01','2026-08-31'),range(1,25)])
    assert pd.MultiIndex.from_frame(d[['Date','Hour']]).equals(grid)
    assert np.array_equal(d.Time_Index,np.arange(len(d)))
    assert d.Dataset_Split.eq(np.where(d.Date.lt('2026-07-01'),'Development','Test')).all()
    assert d.Weekday.eq(d.Date.dt.dayofweek).all() and d.Month.eq(d.Date.dt.month).all()
    for name,split,n in [('aqhi_development.csv','Development',8760),('aqhi_test.csv','Test',1488)]:
        x=pd.read_csv(ROOT/'data/processed'/name,parse_dates=['Date'])
        assert len(x)==n
        pd.testing.assert_frame_equal(x,d[d.Dataset_Split.eq(split)].reset_index(drop=True))
    rebuilt=scenario_data(d,'main')
    for c in HISTORY:np.testing.assert_allclose(d[c],rebuilt[c],atol=1e-12,equal_nan=True)
    return d


def load_models():
    models={}; specs=[]; notes=[]
    for part in ['part3','part4']:
        m=pd.read_csv(ROOT/f'models/{part}/model_manifest.csv')
        for r in m.to_dict('records'):
            name=f"{r['Model']} {r['Feature_Group']}" if part=='part3' else r['Model']
            path=ROOT/f'models/{part}'/r['Model_File']
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',InconsistentVersionWarning)
                model=joblib.load(path)
            notes.extend(str(w.message) for w in caught)
            if part=='part3':
                assert np.isclose(model.named_steps['model'].alpha,r['Alpha'])
            else:
                spl=model.named_steps['features'].named_transformers_['hour']
                assert spl.n_knots==r['N_Knots']==4 and spl.degree==3
                assert spl.extrapolation=='periodic'
            models[name]=model
            specs.append({'Name':name,'Part':part,'File':str(path.relative_to(ROOT)),
                          'SHA256':hashlib.sha256(path.read_bytes()).hexdigest(),
                          'Alpha':r.get('Alpha'),'Knots':r.get('N_Knots')})
    return models,specs,sorted(set(notes))


def cv_audit(dev):
    complete=p2.common_rows(dev)
    expected=[]
    for fold,(tr,va) in enumerate(TimeSeriesSplit(n_splits=4,test_size=720).split(complete),1):
        x=complete.iloc[va]
        expected.extend([(fold,int(i),float(y)) for i,y in zip(x.Time_Index,x.AQHI)])
    target=pd.DataFrame(expected,columns=['Fold','Time_Index','Actual'])
    combined=[]; checks=[]
    for part in ['part2','part3','part4']:
        x=pd.read_csv(ROOT/f'results/{part}/model_cv_predictions.csv')
        for (model,group),p in x.groupby(['Model','Feature_Group']):
            keys=p[['Fold','Time_Index','Actual']].sort_values(['Fold','Time_Index']).reset_index(drop=True)
            pd.testing.assert_frame_equal(keys,target,check_dtype=False)
            assert not p.duplicated(['Fold','Time_Index']).any()
            np.testing.assert_allclose(abs(p.Actual-p.Predicted),p.Absolute_Error,atol=1e-12)
            checks.append({'Part':part,'Model':model,'Feature_Group':group,'Rows':len(p),'Aligned':True})
        x['Part']=part;combined.append(x)
    # Baseline deduplication
    a=combined[0];b=combined[2]
    for name in p2.MODEL_NAMES:
        x=a[a.Model.eq(name)].sort_values(['Fold','Time_Index'])
        y=b[b.Model.eq(name)].sort_values(['Fold','Time_Index'])
        np.testing.assert_allclose(x.Predicted,y.Predicted,atol=1e-10)
    b=b[~b.Model.isin(p2.MODEL_NAMES)]
    allcv=pd.concat([a,combined[1],b],ignore_index=True)
    allcv['Name']=allcv.apply(lambda r:f'{r.Model} {r.Feature_Group}' if r.Part=='part3' else r.Model,axis=1)
    # Final model configurations
    final_names=set(load_models()[0])|set(p2.MODEL_NAMES)
    allcv=allcv[allcv.Name.isin(final_names)]
    rows=[]
    for name,x in allcv.groupby('Name'):
        fold_scores=[metrics(g.Actual,g.Predicted) for _,g in x.groupby('Fold')]
        rows.append({'Model':name,'CV_N':len(x),'CV_MAE':np.mean([z['MAE'] for z in fold_scores]),
                     'CV_RMSE':np.mean([z['RMSE'] for z in fold_scores])})
    allcv.to_csv(ROOT/'results/part5/team_cv_predictions.csv',index=False)
    pd.DataFrame(checks).to_csv(ROOT/'results/part5/cv_alignment_audit.csv',index=False)
    pd.DataFrame(rows).to_csv(ROOT/'results/part5/team_cv_metrics.csv',index=False)
    target.to_csv(ROOT/'results/part5/common_cv_keys.csv',index=False)
    # CV-based model selection
    s=pd.DataFrame(rows)
    return {'CV_MAE_choice':s.sort_values('CV_MAE').iloc[0].Model,
            'CV_RMSE_choice':s.sort_values('CV_RMSE').iloc[0].Model}


def predictions(models,base,frame):
    out=p2.predict_models(base,frame)
    for name,model in models.items():
        cols=getattr(model,'feature_names_in_',frame.columns)
        out[name]=model.predict(frame[list(cols)])
    return out


def main():
    d=inputs();saved,specs,notes=load_models()
    choices=cv_audit(d[d.Dataset_Split.eq('Development')])
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['data/processed','models','scripts/part2','results/part2','results/part3','results/part4'] for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    manifest={'status':'prespecified team models for temporal holdout evaluation','models':specs,
              'primary':'load Part3/4 unchanged; fit Part2 OLS on development with author interface',
              'sensitivity':'same frozen hyperparameters, coefficients refit on scenario development only',
              'cv':'4 folds, 720 complete rows each; arithmetic mean of per-fold metrics',
              'choices_before_test':choices,'input_sha256':hashes,'load_version_warnings':notes,
              'versions':{m:importlib.metadata.version(m) for m in ['numpy','pandas','scikit-learn','scipy','joblib','matplotlib']}}
    (ROOT/'results/part5/frozen_team_manifest.json').write_text(json.dumps(manifest,indent=2))
    allpred=[];scores=[];flows=[];accept=[]
    for scenario in SCENARIOS:
        s=features(scenario_data(d,scenario));train=s[s.Dataset_Split.eq('Development')&s.Eligible]
        test=s[s.Dataset_Split.eq('Test')&s.Eligible]
        base=p2.fit_models(train)
        if scenario=='main':
            models=saved
            # Model reload and development refit check
            for name,m in saved.items():
                cols=list(m.feature_names_in_);probe=train.iloc[:100]
                fresh=clone(m).fit(train[cols],train.AQHI)
                delta=float(np.max(abs(m.predict(probe[cols])-fresh.predict(probe[cols]))))
                assert delta<1e-7,(name,delta)
                accept.append({'Model':name,'Check':'dev refit compatibility (primary remains delivered model)','Max_absolute_difference':delta})
        else:
            models={name:clone(m).fit(train[list(m.feature_names_in_)],train.AQHI) for name,m in saved.items()}
        out=predictions(models,base,test)
        for name in out:
            scores.append({'Scenario':scenario,'Model':name,**metrics(test.AQHI,out[name])})
            x=test[['Time_Index','Date','Hour','Is_substituted','Lag_1']].copy()
            x['Actual']=test.AQHI;x['Predicted']=out[name];x['Residual']=out[name]-test.AQHI
            x['Absolute_Error']=abs(x.Residual);x['Model']=name;x['Scenario']=scenario;allpred.append(x)
        for split in ['Development','Test']:
            x=s[s.Dataset_Split.eq(split)]
            flows.append({'Scenario':scenario,'Split':split,'Positions':len(x),'Common_N':int(x.Eligible.sum()),'Missing_target':int(x.AQHI.isna().sum()),'Missing_history':int(x[HISTORY].isna().any(axis=1).sum())})
        test[['Time_Index','Date','Hour','AQHI']].to_csv(ROOT/f'results/part5/common_test_{scenario}.csv',index=False)
    p=pd.concat(allpred,ignore_index=True);score=pd.DataFrame(scores)
    p.to_csv(ROOT/'results/part5/team_test_predictions.csv',index=False);score.to_csv(ROOT/'results/part5/test_metrics.csv',index=False)
    pd.DataFrame(flows).to_csv(ROOT/'results/part5/sample_flow.csv',index=False)
    pd.DataFrame(accept).to_csv(ROOT/'results/part5/model_load_acceptance.csv',index=False)
    groups=[]
    for (scenario,name),x in p.groupby(['Scenario','Model']):
        for month,g in x.groupby(pd.to_datetime(x.Date).dt.strftime('%Y-%m')):
            groups.append({'Scenario':scenario,'Model':name,'Month':month,**metrics(g.Actual,g.Predicted)})
    pd.DataFrame(groups).to_csv(ROOT/'results/part5/monthly_metrics.csv',index=False)
    changes=[]
    for name,x in p[p.Scenario.eq('main')].groupby('Model'):
        for change,g in x.groupby(np.sign(x.Actual-x.Lag_1).map({-1:'decrease',0:'unchanged',1:'increase'})):
            changes.append({'Model':name,'Observed_change':change,**metrics(g.Actual,g.Predicted)})
    pd.DataFrame(changes).to_csv(ROOT/'results/part5/errors_by_observed_change.csv',index=False)
    matched=[]
    for scenario in SCENARIOS[1:]:
        ids=set(p[p.Scenario.eq(scenario)].Time_Index)
        for label in ['main',scenario]:
            for name,x in p[p.Scenario.eq(label)&p.Time_Index.isin(ids)].groupby('Model'):
                matched.append({'Sensitivity':scenario,'Prediction_scenario':label,'Model':name,**metrics(x.Actual,x.Predicted)})
    pd.DataFrame(matched).to_csv(ROOT/'results/part5/matched_sensitivity_metrics.csv',index=False)
    for rel,h in hashes.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h
    plot(p,score)
    print(score[score.Scenario.eq('main')].sort_values('RMSE').to_string(index=False))
    print('Frozen CV choices:',choices)


def plot(p,score):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    s=score[score.Scenario.eq('main')].sort_values('RMSE',ascending=False)
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,metric in zip(axs,['MAE','RMSE']):
        ax.barh(s.Model,s[metric],color=['#c47c32' if n=='Persistence' else '#32758a' for n in s.Model]);ax.set_xlabel(metric+' (AQHI)')
    fig.suptitle('AQHI forecasting performance on 1,450 common test observations')
    fig.savefig(ROOT/'figures/part5/01_team_test_metrics.png',dpi=180);plt.close(fig)
    cv=pd.read_csv(ROOT/'results/part5/team_cv_metrics.csv').merge(s,on='Model')
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,metric in zip(axs,['MAE','RMSE']):
        x=np.arange(len(cv));ax.bar(x-.18,cv['CV_'+metric],width=.36,label='Development CV mean');ax.bar(x+.18,cv[metric],width=.36,label='Independent test')
        ax.set_xticks(x,cv.Model,rotation=65,ha='right',fontsize=7);ax.set_ylabel(metric);ax.legend(fontsize=8)
    fig.savefig(ROOT/'figures/part5/02_cv_and_test.png',dpi=180);plt.close(fig)
    names=['Persistence','OLS (history + calendar)','Spline (history + hour)','Spline (history + all calendar)']
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name in names:
        x=score[score.Model.eq(name)].set_index('Scenario').loc[SCENARIOS]
        for ax,metric in zip(axs,['MAE','RMSE']):ax.plot(SCENARIOS,x[metric],marker='o',label=name);ax.set_ylabel(metric);ax.tick_params(axis='x',rotation=20)
    axs[1].legend(fontsize=7);fig.suptitle('Sensitivity checks; samples differ across star exclusions')
    fig.savefig(ROOT/'figures/part5/03_sensitivity.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(11,6),layout='constrained')
    for name in names:
        x=p[p.Scenario.eq('main')&p.Model.eq(name)]
        week=x[pd.to_datetime(x.Date).lt('2026-07-08')]
        axs[0].plot(week.Time_Index-8760,week.Predicted,label=name,lw=1)
        hourly=x.groupby('Hour').Absolute_Error.mean();axs[1].plot(hourly.index,hourly,label=name)
    axs[0].plot(week.Time_Index-8760,week.Actual,color='black',label='Observed',lw=1)
    axs[0].set(xlabel='Hour positions since test start',ylabel='AQHI',title='First seven test days');axs[0].legend(fontsize=7,ncol=2)
    axs[1].set(xlabel='Original reported Hour',ylabel='MAE',title='Test errors by reported hour')
    fig.savefig(ROOT/'figures/part5/04_predictions_and_hourly_errors.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
