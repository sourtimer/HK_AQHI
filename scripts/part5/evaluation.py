"""Shared evaluation contract. Public CSV inputs are never modified."""
import numpy as np
import pandas as pd

HISTORY = ['Lag_1', 'Lag_24', 'Lag_168', 'Rolling_Mean_24']
CALENDAR = ['Hour', 'Weekday', 'Month']
SCENARIOS = ['main', 'code10', 'no_star_target', 'no_star_history']


def scenario_data(frame, scenario):
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown scenario: {scenario}')
    d = frame.copy()
    # Preserve hourly grid
    if scenario == 'code10':
        top = d.AQHI_raw.astype(str).str.contains('10+', regex=False)
        d.loc[top, 'AQHI'] = 10.0
    for lag in [1, 24, 168]:
        d[f'Lag_{lag}'] = d.AQHI.shift(lag)
    d['Rolling_Mean_24'] = d.AQHI.shift(1).rolling(24, min_periods=24).mean()
    star = d.Is_substituted
    if star.dtype != bool:
        star = star.astype(str).str.lower().eq('true')
    eligible = d[['AQHI'] + HISTORY].notna().all(axis=1)
    if scenario in ['no_star_target', 'no_star_history']:
        eligible &= ~star
    if scenario == 'no_star_history':
        contaminated = star.shift(1).rolling(24, min_periods=24).max().fillna(1).astype(bool)
        for lag in [1, 24, 168]:
            contaminated |= star.shift(lag, fill_value=True)
        eligible &= ~contaminated
    d['Eligible'] = eligible
    return d


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if len(y) == 0 or y.shape != pred.shape or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError('Metrics require aligned, finite, nonempty arrays')
    err = pred - y
    return {'N': len(y), 'MAE': float(np.mean(np.abs(err))),
            'RMSE': float(np.sqrt(np.mean(err**2))), 'Bias': float(np.mean(err))}



def score_external(truth, predictions):
    required = {'Time_Index', 'Model', 'y_pred'}
    if not required.issubset(predictions):
        raise ValueError(f'Missing columns: {required - set(predictions)}')
    if predictions.empty or predictions.Model.isna().any():
        raise ValueError('No predictions or missing Model')
    if predictions.duplicated(['Model', 'Time_Index']).any():
        raise ValueError('Duplicate model-time keys')
    keys = set(truth.Time_Index)
    rows = []
    for model, p in predictions.groupby('Model'):
        if set(p.Time_Index) != keys:
            raise ValueError(f'{model}: expected exactly {len(keys)} common sample keys; no silent dropping')
        x = truth.merge(p, on='Time_Index', validate='one_to_one')
        if 'y_true' in x and not np.allclose(x.AQHI, x.y_true, equal_nan=False):
            raise ValueError(f'{model}: submitted y_true differs from canonical target')
        rows.append({'Model': model, **metrics(x.AQHI, x.y_pred)})
    return pd.DataFrame(rows)
