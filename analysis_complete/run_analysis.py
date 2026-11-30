"""Red wine comparison. Train/learning curves first, then one cached test evaluation.
Run: python run_analysis.py train; python run_analysis.py evaluate
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import numpy as np
import pandas as pd
import joblib
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, confusion_matrix

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
SEED = 20261109
C_GRID = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
RF_GRID = {'max_features': ['sqrt', 0.5, 1.0], 'min_samples_leaf': [1, 3, 5, 10]}
B = 20000
N_JOBS = 4

def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2))

def load_data():
    candidates = [HERE / 'winequality-red.csv', HERE.parent / 'winequality-red.csv', HERE.parent / 'final_checkpoint/winequality-red.csv']
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError('Place the original UCI winequality-red.csv beside this script.')
    raw = pd.read_csv(path, sep=';')
    clean = raw.drop_duplicates().copy()
    clean.index.name = 'source_row'
    X = clean.drop(columns='quality')
    y = clean.quality.ge(6).astype(int)
    assert X.shape[1] == 11 and not X.isna().any().any()
    assert not X.duplicated().any(), 'Repeated features require group-based splitting.'
    tr, te = train_test_split(np.arange(len(clean)), test_size=0.2, stratify=y, random_state=SEED)
    return path, raw, clean, X, y, tr, te

def model_grid(name):
    if name == 'LR':
        return Pipeline([('scale', StandardScaler()), ('logistic', LogisticRegression(solver='lbfgs', max_iter=5000, random_state=SEED))]), {'logistic__C': C_GRID}
    if name == 'RF':
        return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1), RF_GRID
    return DummyClassifier(strategy='prior'), {}

def search_model(name, X, y, folds):
    model, grid = model_grid(name)
    search = GridSearchCV(model, grid, scoring='accuracy', cv=folds, n_jobs=N_JOBS, refit=True, error_score='raise')
    return search.fit(X, y)

def metrics(y, pred, prob):
    return {'error': float(1-accuracy_score(y, pred)), 'accuracy': float(accuracy_score(y, pred)),
            'f1': float(f1_score(y, pred)), 'auc': float(roc_auc_score(y, prob)),
            'log_loss': float(log_loss(y, prob))}

def train():
    if (OUT / 'test_predictions.csv').exists():
        raise RuntimeError('This run already has test predictions. Reuse the saved outputs for reporting.')
    path, raw, clean, X, y, tr, te = load_data()
    Xt, yt = X.iloc[tr], y.iloc[tr]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xt, yt))
    data_audit = {'raw_n': len(raw), 'duplicates_removed': len(raw)-len(clean), 'unique_n': len(clean),
                  'positive_n': int(y.sum()), 'positive_share': float(y.mean()), 'train_n': len(tr), 'test_n': len(te),
                  'data_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    pd.DataFrame({'source_row': clean.index, 'partition': np.where(np.isin(np.arange(len(clean)), tr), 'train', 'test')}).to_csv(OUT / 'split_manifest.csv', index=False)
    n = len(tr)
    oof = pd.DataFrame({'source_row': clean.index[tr], 'actual': yt.to_numpy(), 'fold': np.zeros(n, dtype=int)})
    for name in ['Majority', 'LR', 'RF']:
        oof[name+'_pred'] = np.full(n, -1)
        oof[name+'_prob'] = np.full(n, np.nan)
    fold_rows, curve_rows, all_grids, full_curve = [], [], [], []
    for fold, (a, b) in enumerate(folds, 1):
        inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED+fold).split(Xt.iloc[a], yt.iloc[a]))
        oof.loc[b, 'fold'] = fold
        assert set(a).isdisjoint(b)
        for name in ['Majority', 'LR', 'RF']:
            search = search_model(name, Xt.iloc[a], yt.iloc[a], inner)
            pred = search.predict(Xt.iloc[b])
            prob = search.predict_proba(Xt.iloc[b])[:, 1]
            oof.loc[b, name+'_pred'] = pred
            oof.loc[b, name+'_prob'] = prob
            scores = metrics(yt.iloc[b], pred, prob)
            fold_rows.append({'fold': fold, 'model': name, 'validation_n': len(b), 'parameters': json.dumps(search.best_params_), **scores})
            grid = pd.DataFrame(search.cv_results_)
            grid['outer_fold'], grid['model'], grid['fraction'] = fold, name, 1.0
            all_grids.append(grid)
            if name != 'Majority':
                full_curve.append({'fold': fold, 'model': name, 'fraction': 1.0, 'n': len(a),
                                   'train_error': 1-accuracy_score(yt.iloc[a], search.predict(Xt.iloc[a])),
                                   'validation_error': scores['error'], 'parameters': json.dumps(search.best_params_)})
            print(f'Outer fold {fold}/5 {name}: error={scores["error"]:.4f}, {search.best_params_}', flush=True)
    assert not oof.isna().any().any()
    oof.to_csv(OUT / 'validation_predictions.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / 'validation_folds.csv', index=False)
    for fold, (a, b) in enumerate(folds, 1):
        rng = np.random.default_rng(SEED+fold)
        shuffled = {label: rng.permutation(a[yt.iloc[a].to_numpy()==label]) for label in [0, 1]}
        for fraction in [0.2, 0.4, 0.6, 0.8]:
            subset = np.concatenate([indices[:int(np.floor(fraction*len(indices)))] for indices in shuffled.values()])
            inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED+fold).split(Xt.iloc[subset], yt.iloc[subset]))
            for name in ['LR', 'RF']:
                search = search_model(name, Xt.iloc[subset], yt.iloc[subset], inner)
                curve_rows.append({'fold': fold, 'model': name, 'fraction': fraction, 'n': len(subset),
                                   'train_error': 1-accuracy_score(yt.iloc[subset], search.predict(Xt.iloc[subset])),
                                   'validation_error': 1-accuracy_score(yt.iloc[b], search.predict(Xt.iloc[b])),
                                   'parameters': json.dumps(search.best_params_)})
                grid = pd.DataFrame(search.cv_results_)
                grid['outer_fold'], grid['model'], grid['fraction'] = fold, name, fraction
                all_grids.append(grid)
            print(f'Learning curve fold {fold}/5, fraction={fraction:.1f} complete', flush=True)
            pd.DataFrame(curve_rows+full_curve).to_csv(OUT / 'learning_curves.csv', index=False)
    pd.concat(all_grids, ignore_index=True).to_csv(OUT / 'nested_grid_results.csv', index=False)
    fitted, chosen = {}, {}
    for name in ['Majority', 'LR', 'RF']:
        search = search_model(name, Xt, yt, folds)
        fitted[name], chosen[name] = search.best_estimator_, search.best_params_
        pd.DataFrame(search.cv_results_).to_csv(OUT / f'full_train_grid_{name}.csv', index=False)
        print(f'Final training search {name}: {search.best_params_}', flush=True)
    assert chosen['LR']['logistic__C'] == 0.01, 'Checkpoint tuning was not reproduced.'
    joblib.dump(fitted, OUT / 'final_models.joblib')
    protocol = {'seed': SEED, 'target': 'quality >= 6', 'threshold': 0.5,
                'outer_folds': 5, 'inner_folds': 5, 'inner_seed': 'SEED + one-based outer fold',
                'C_grid': C_GRID, 'RF_grid': RF_GRID, 'RF_trees': 300,
                'learning_fractions': [0.2, 0.4, 0.6, 0.8, 1.0], 'learning_subsets': 'nested class-stratified prefixes',
                'selected_parameters': chosen, 'bootstrap_replicates': B,
                'permutation': 'exact two-sided within-wine prediction swaps; binomial discordant-count implementation',
                'data': data_audit, 'status': 'Model choices frozen before evaluating the reserved test partition',
                'versions': {'python': platform.python_version(), **{p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'scipy', 'matplotlib']}}}
    write_json('frozen_protocol.json', protocol)
    print('TRAINING COMPLETE. Protocol saved; test predictions have not been computed.', flush=True)

def paired_summary(frame, stage):
    actual = frame.actual.to_numpy()
    names = ['Majority', 'LR', 'RF']
    errors = np.column_stack([(frame[name+'_pred'].to_numpy()!=actual).astype(int) for name in names])
    delta = errors[:, 1]-errors[:, 2]
    rng = np.random.default_rng(SEED)
    boot = np.empty((B, 4))
    for start in range(0, B, 1000):
        stop = min(start+1000, B)
        indices = rng.integers(len(frame), size=(stop-start, len(frame)))
        boot[start:stop, :3] = errors[indices].mean(axis=1)
        boot[start:stop, 3] = delta[indices].mean(axis=1)
    bounds = np.quantile(boot, [0.025, 0.975], axis=0)
    rows = []
    for j, name in enumerate(names):
        rows.append({'stage': stage, 'model': name, **metrics(actual, frame[name+'_pred'], frame[name+'_prob']),
                     'ci_low': bounds[0, j], 'ci_high': bounds[1, j],
                     'error_se': errors[:, j].std(ddof=1)/np.sqrt(len(frame))})
    lr_correct = errors[:, 1]==0
    rf_correct = errors[:, 2]==0
    both_correct = int(np.sum(lr_correct & rf_correct))
    lr_only = int(np.sum(lr_correct & ~rf_correct))
    rf_only = int(np.sum(~lr_correct & rf_correct))
    both_wrong = int(np.sum(~lr_correct & ~rf_correct))
    discordant = lr_only+rf_only
    p = float(binomtest(rf_only, discordant, 0.5, alternative='two-sided').pvalue) if discordant else 1.0
    paired = {'stage': stage, 'n': len(frame), 'gap_LR_minus_RF': float(delta.mean()),
              'ci_low': float(bounds[0, 3]), 'ci_high': float(bounds[1, 3]), 'permutation_p': p,
              'both_correct': both_correct, 'LR_only_correct': lr_only, 'RF_only_correct': rf_only,
              'both_wrong': both_wrong, 'discordant_n': discordant,
              'inference_scope': 'Fixed fitted models; validation additionally has overlapping training folds, so validation inference is descriptive.'}
    assert both_correct+lr_only+rf_only+both_wrong == len(frame)
    pd.DataFrame(rows).to_csv(OUT / f'{stage}_metrics.csv', index=False)
    write_json(f'{stage}_paired.json', paired)
    return paired

def evaluate():
    protocol = json.loads((OUT / 'frozen_protocol.json').read_text())
    path, raw, clean, X, y, tr, te = load_data()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol['data']['data_sha256']
    file = OUT / 'test_predictions.csv'
    if not file.exists():
        fitted = joblib.load(OUT / 'final_models.joblib')
        predictions = pd.DataFrame({'source_row': clean.index[te], 'actual': y.iloc[te].to_numpy()})
        for name, model in fitted.items():
            probability = model.predict_proba(X.iloc[te])[:, 1]
            predictions[name+'_prob'] = probability
            predictions[name+'_pred'] = model.predict(X.iloc[te])
        predictions.to_csv(file, index=False)
        write_json('test_evaluation_record.json', {'frozen_protocol_sha256': hashlib.sha256((OUT / 'frozen_protocol.json').read_bytes()).hexdigest(),
                                                'predictions_sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
                                                'note': 'First final predictions cached; subsequent evaluation commands reuse this file.'})
    test = pd.read_csv(file)
    validation = pd.read_csv(OUT / 'validation_predictions.csv')
    for stage, frame in [('validation', validation), ('test', test)]:
        print(json.dumps(paired_summary(frame, stage), indent=2), flush=True)
    confusion = {name: confusion_matrix(test.actual, test[name+'_pred']).tolist() for name in ['Majority', 'LR', 'RF']}
    write_json('test_confusion.json', confusion)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['train', 'evaluate'])
    stage = parser.parse_args().stage
    train() if stage == 'train' else evaluate()
