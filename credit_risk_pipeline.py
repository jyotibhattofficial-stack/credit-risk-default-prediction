# -*- coding: utf-8 -*-
"""
Leakage-resistant evaluation of lightweight ML models for credit risk prediction.

Runs the full analysis reported in the paper in one pass:
  1. Repeated stratified 5x3-fold cross-validation (Logistic Regression, Decision Tree,
     Random Forest, XGBoost) on the training split
  2. Held-out test evaluation at threshold 0.5 and at an F1-optimal threshold
  3. Corrected resampled paired t-test (Nadeau & Bengio) on cross-validated ROC-AUC
  4. Global SHAP feature importance (1000-row test sample)
  5. Subgroup fairness metrics by Age group (median split) and Marital Status

Usage:
    python credit_risk_pipeline.py --data path/to/loan_default.csv --out results_final.json

Dataset (not redistributed here): https://www.kaggle.com/datasets/nikhil1e9/loan-default
"""

import argparse
import json

import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_SEED = 42
N_SPLITS = 5
N_REPEATS = 3
SHAP_SAMPLE_SIZE = 1000

NUMERIC_COLS = ['Age', 'Income', 'LoanAmount', 'CreditScore', 'MonthsEmployed',
                'NumCreditLines', 'InterestRate', 'LoanTerm', 'DTIRatio']
ORDINAL_COLS = ['Education']
ORDINAL_CATEGORIES = [['High School', "Bachelor's", "Master's", "PhD"]]
ONEHOT_COLS = ['EmploymentType', 'MaritalStatus', 'LoanPurpose']
BINARY_COLS = ['HasMortgage', 'HasDependents', 'HasCoSigner']


def build_preprocessor():
    return ColumnTransformer(transformers=[
        ('num', StandardScaler(), NUMERIC_COLS),
        ('ord', OrdinalEncoder(categories=ORDINAL_CATEGORIES), ORDINAL_COLS),
        ('onehot', OneHotEncoder(handle_unknown='ignore'), ONEHOT_COLS),
        ('bin', OneHotEncoder(drop='if_binary', handle_unknown='ignore'), BINARY_COLS),
    ])


def build_models(pos_weight):
    return {
        'lr': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_SEED),
        'dt': DecisionTreeClassifier(class_weight='balanced', random_state=RANDOM_SEED),
        'rf': RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                     min_samples_leaf=5, random_state=RANDOM_SEED, n_jobs=-1),
        'xgb': XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6,
                             scale_pos_weight=pos_weight, eval_metric='logloss',
                             random_state=RANDOM_SEED, n_jobs=-1),
    }


def evaluate_predictions(y_true, y_pred, y_prob):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, y_prob),
        'pr_auc': average_precision_score(y_true, y_prob),
        'brier': brier_score_loss(y_true, y_prob),
    }


def nadeau_bengio_corrected_ttest(diffs, n_train, n_test):
    """Corrected resampled paired t-test (Nadeau & Bengio, 2003)."""
    n = len(diffs)
    mean_diff = np.mean(diffs)
    var_diff = np.var(diffs, ddof=1)
    correction = (1 / n) + (n_test / n_train)
    denom = np.sqrt(correction * var_diff)
    t_stat = mean_diff / denom if denom > 0 else 0.0
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1))
    return t_stat, p_val


def subgroup_fairness_metrics(y_true, y_pred, y_prob, group_labels):
    """For each unique value in group_labels, compute TPR, FPR, predicted-positive rate,
    Brier score, and base rate. Returns a dict keyed by group."""
    out = {}
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)
    group_labels = np.asarray(group_labels)
    for g in np.unique(group_labels):
        mask = group_labels == g
        n = int(mask.sum())
        if n == 0:
            continue
        yt, yp, ypr = y_true[mask], y_pred[mask], y_prob[mask]
        tp = int(((yt == 1) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        tpr = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
        fpr = fp / (fp + tn) if (fp + tn) > 0 else float('nan')
        pred_pos_rate = (tp + fp) / n
        base_rate = yt.mean()
        brier = brier_score_loss(yt, ypr) if len(np.unique(yt)) > 1 else float('nan')
        out[str(g)] = {'n': n, 'tpr': tpr, 'fpr': fpr, 'predicted_positive_rate': pred_pos_rate,
                       'base_rate': float(base_rate), 'brier': brier}
    return out


def get_shap_values_binary(shap_values):
    """Handle different SHAP output shapes across shap versions
    (older: list of 2 arrays for binary classification; newer: 3D array (n, features, classes))."""
    if isinstance(shap_values, list):
        return shap_values[1]
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def main(data_path, out_path):
    # ------------------------------------------------------------------ data
    df = pd.read_csv(data_path)
    df = df.drop(columns=['LoanID'])  # identifier, not a predictor (see paper, leakage correction)

    # Keep Age and MaritalStatus for the fairness analysis BEFORE they are encoded/scaled
    fairness_attrs = df[['Age', 'MaritalStatus']].copy()
    fairness_attrs['AgeGroup'] = np.where(
        fairness_attrs['Age'] < fairness_attrs['Age'].median(), 'Younger', 'Older')

    X = df.drop(columns=['Default'])
    y = df['Default']

    X_train, X_test, y_train, y_test, fair_train, fair_test = train_test_split(
        X, y, fairness_attrs, test_size=0.2, stratify=y, random_state=RANDOM_SEED)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print('Train:', X_train.shape, 'Test:', X_test.shape, 'pos_weight:', pos_weight)
    print('Age median used for AgeGroup split:', fairness_attrs['Age'].median())
    print('Test set AgeGroup counts:\n', fair_test['AgeGroup'].value_counts())
    print('Test set MaritalStatus counts:\n', fair_test['MaritalStatus'].value_counts())

    # ----------------------------------------------------- cross-validation
    models = build_models(pos_weight)
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_SEED)
    scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision']

    cv_results = {}
    fitted_pipelines = {}
    for name, clf in models.items():
        pipe = Pipeline([('prep', build_preprocessor()), ('clf', clf)])
        print(f'Running CV for {name}... (this can take several minutes)')
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_results[name] = {m: {'mean': float(np.mean(scores[f'test_{m}'])),
                                'std': float(np.std(scores[f'test_{m}'])),
                                'raw': scores[f'test_{m}'].tolist()}
                            for m in scoring}
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe
        print(f'  {name} done. Mean ROC-AUC: {cv_results[name]["roc_auc"]["mean"]:.3f}')
    print('All CV runs complete.')

    # ------------------------------------------------------- held-out test
    test_results = {}
    best_thresholds = {}
    for name, pipe in fitted_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred_default = (y_prob >= 0.5).astype(int)

        # F1-optimal threshold is chosen on the TRAINING set only
        train_prob = pipe.predict_proba(X_train)[:, 1]
        prec, rec, thresh = precision_recall_curve(y_train, train_prob)
        f1_scores = 2 * prec * rec / (prec + rec + 1e-9)
        best_idx = np.argmax(f1_scores[:-1]) if len(thresh) > 0 else 0
        best_threshold = float(thresh[best_idx]) if len(thresh) > 0 else 0.5
        best_thresholds[name] = best_threshold
        y_pred_tuned = (y_prob >= best_threshold).astype(int)

        test_results[name] = {
            'threshold_0.5': evaluate_predictions(y_test, y_pred_default, y_prob),
            'threshold_tuned': {**evaluate_predictions(y_test, y_pred_tuned, y_prob),
                                'threshold_used': best_threshold},
        }
        test_results[name]['threshold_0.5']['confusion_matrix'] = \
            confusion_matrix(y_test, y_pred_default).tolist()
        test_results[name]['threshold_tuned']['confusion_matrix'] = \
            confusion_matrix(y_test, y_pred_tuned).tolist()
        print(name, 'test ROC-AUC:', test_results[name]['threshold_0.5']['roc_auc'],
              '| tuned threshold:', best_threshold)
    print('Held-out test evaluation complete.')

    # ----------------------------------------------------- significance tests
    stat_tests = {}
    model_names = list(cv_results.keys())
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            a, b = model_names[i], model_names[j]
            diffs = np.array(cv_results[a]['roc_auc']['raw']) - np.array(cv_results[b]['roc_auc']['raw'])
            t_stat, p_val = nadeau_bengio_corrected_ttest(diffs, n_train=len(X_train), n_test=len(X_test))
            stat_tests[f'{a}_vs_{b}'] = {'t_stat': float(t_stat), 'p_value': float(p_val),
                                         'mean_diff': float(np.mean(diffs))}
    print('Statistical tests (ROC-AUC, corrected resampled t-test):')
    for k, v in stat_tests.items():
        print(f"  {k}: t={v['t_stat']:.3f}, p={v['p_value']:.4f}, mean_diff={v['mean_diff']:.4f}")

    # ------------------------------------------------------------------ SHAP
    # SHAP on a 1000-row random sample of the test set (full-set TreeExplainer on the
    # 300-tree Random Forest can exhaust memory).
    X_test_shap_sample = X_test.sample(n=min(SHAP_SAMPLE_SIZE, len(X_test)), random_state=RANDOM_SEED)

    shap_summary = {}
    for name, pipe in fitted_pipelines.items():
        try:
            X_sample_transformed = pipe.named_steps['prep'].transform(X_test_shap_sample)
            feature_names = pipe.named_steps['prep'].get_feature_names_out()
            clf = pipe.named_steps['clf']
            if name in ('dt', 'rf', 'xgb'):
                explainer = shap.TreeExplainer(clf)
                raw_shap = explainer.shap_values(X_sample_transformed)
            else:
                explainer = shap.LinearExplainer(clf, X_sample_transformed)
                raw_shap = explainer.shap_values(X_sample_transformed)
            shap_values = get_shap_values_binary(raw_shap)
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            ranked = sorted(zip(feature_names, mean_abs_shap), key=lambda x: -x[1])
            shap_summary[name] = [(f, float(v)) for f, v in ranked[:10]]
            print(name, 'top 3 features:', shap_summary[name][:3])
        except Exception as e:  # keep going so one model's SHAP failure does not lose all results
            shap_summary[name] = f'SHAP failed: {e}'
            print(name, 'SHAP failed:', e)
    print(f'SHAP complete (on {len(X_test_shap_sample)}-row sample).')

    # -------------------------------------------------------------- fairness
    # Age (median split into Younger/Older) and Marital Status; both are protected
    # attributes under the US Equal Credit Opportunity Act (ECOA).
    fairness_results = {}
    for name, pipe in fitted_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        thr = best_thresholds[name]
        y_pred = (y_prob >= thr).astype(int)

        fairness_results[name] = {
            'threshold_used': thr,
            'by_age_group': subgroup_fairness_metrics(y_test, y_pred, y_prob, fair_test['AgeGroup']),
            'by_marital_status': subgroup_fairness_metrics(y_test, y_pred, y_prob,
                                                           fair_test['MaritalStatus']),
        }
        age_groups = fairness_results[name]['by_age_group']
        if 'Younger' in age_groups and 'Older' in age_groups:
            tpr_gap = abs(age_groups['Younger']['tpr'] - age_groups['Older']['tpr'])
            print(f"{name}: Age-group TPR gap = {tpr_gap:.4f}")
    print('\nFairness analysis complete.')

    # ---------------------------------------------------------------- output
    output = {
        'cv_results': cv_results,
        'held_out_test_results': test_results,
        'statistical_tests': stat_tests,
        'shap_top10_by_model': shap_summary,
        'shap_sample_size': int(len(X_test_shap_sample)),
        'fairness_results': fairness_results,
        'config': {'seed': RANDOM_SEED, 'n_splits': N_SPLITS, 'n_repeats': N_REPEATS,
                   'test_size': 0.2, 'pos_weight_used_for_xgb': float(pos_weight),
                   'age_median_used_for_split': float(fairness_attrs['Age'].median())},
    }
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f'Saved {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, help='Path to the Kaggle loan-default CSV file')
    parser.add_argument('--out', default='results_final.json', help='Output JSON path')
    args = parser.parse_args()
    main(args.data, args.out)
