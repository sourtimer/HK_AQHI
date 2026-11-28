"""Rebuild all AQHI outputs from the original monthly CSV files."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

STAGES = [
    ('Data preparation', 'part1', ['01_load_data.py', '02_clean_data.py', '03_descriptive_stats.py', '04_eda_visualization.py', '05_validate_data.py', '06_prepare_model_data.py']),
    ('Baseline models', 'part2', ['aqhi_baselines.py']),
    ('Regularized regression', 'part3', ['01_data_audit.py', '02_feature_engineering.py', '03_cv_diagnostics.py', '04_ridge_regression.py', '05_ridge_cv_refined.py', '06_lasso_regression.py', '07_feature_selection_analysis.py', '08_lasso_stability.py', '09_results_visualization.py', '10_feature_ablation.py', '11_model_diagnostics.py', '12_model_export.py', '13_model_acceptance.py']),
    ('Periodic splines', 'part4', ['aqhi_splines.py', 'verify_outputs.py']),
    ('Independent evaluation', 'part5', ['run_team_evaluation.py', 'paired_uncertainty.py', 'verify_outputs.py']),
]


def main():
    env = os.environ.copy()
    env.update({'MPLBACKEND': 'Agg', 'PYTHONUTF8': '1', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
    for part in range(1, 6):
        for folder in ('results', 'figures'):
            (ROOT / folder / f'part{part}').mkdir(parents=True, exist_ok=True)
    for title, part, scripts in STAGES:
        print(f'\n=== {title} ===', flush=True)
        for script in scripts:
            path = ROOT / 'scripts' / part / script
            print(f'Running {part}/{script}', flush=True)
            subprocess.run([sys.executable, str(path)], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, '-m', 'pytest', '-q', str(ROOT / 'tests')], cwd=ROOT, env=env, check=True)
    print('\nAll stages completed.', flush=True)


if __name__ == '__main__':
    main()
