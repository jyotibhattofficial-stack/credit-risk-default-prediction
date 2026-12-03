# Credit Risk Default Prediction: Leakage-Resistant Evaluation

Code accompanying the paper **"Leakage-Resistant Evaluation of Lightweight Machine Learning Models for Credit Risk Prediction: A Reproducible Accuracy–Interpretability–Fairness Study"** (Jyoti Bhatt).

The script compares four lightweight models (Logistic Regression, Decision Tree, Random Forest, XGBoost) for loan-default prediction and reports performance, statistical significance, SHAP feature importance, and subgroup fairness in a single run.

## What the script does

1. Drops the `LoanID` identifier column (it is not a predictor) and makes a stratified 80/20 train/test split.
2. Runs repeated stratified 5×3-fold cross-validation on the training split. All preprocessing sits inside the pipeline, so it is fit only on each training fold (no leakage).
3. Evaluates each fitted model on the held-out test set at threshold 0.5 and at an F1-optimal threshold chosen on the training set only.
4. Tests ROC-AUC differences between model pairs with the Nadeau–Bengio corrected resampled paired t-test.
5. Computes global SHAP feature importance on a 1000-row random sample of the test set.
6. Computes subgroup TPR, FPR, predicted-positive rate, Brier score and base rate by Age group (median split, Younger/Older) and Marital Status.
7. Writes everything to one JSON file (`results_final.json` by default).

## Dataset

The dataset is **not included** in this repository. Download it from Kaggle (Loan Default Prediction Dataset) and check the license shown on that page before use:

https://www.kaggle.com/datasets/nikhil1e9/loan-default

Expected columns: `LoanID`, `Age`, `Income`, `LoanAmount`, `CreditScore`, `MonthsEmployed`, `NumCreditLines`, `InterestRate`, `LoanTerm`, `DTIRatio`, `Education`, `EmploymentType`, `MaritalStatus`, `HasMortgage`, `HasDependents`, `LoanPurpose`, `HasCoSigner`, `Default`.

## How to run

```bash
git clone https://github.com/<your-username>/credit-risk-default-prediction.git
cd credit-risk-default-prediction
pip install -r requirements.txt
python credit_risk_pipeline.py --data path/to/loan_default.csv --out results_final.json
```

Cross-validation of four models (including a 300-tree Random Forest) takes several minutes, depending on your CPU.

## Reproducibility

- Random seed: **42** (train/test split, cross-validation folds, all models, SHAP sampling).
- Fixed model configurations, no hyperparameter search (see Table 2 in the paper):
  - Logistic Regression: `max_iter=1000`, `class_weight='balanced'`
  - Decision Tree: `class_weight='balanced'`, unconstrained depth
  - Random Forest: `n_estimators=300`, `min_samples_leaf=5`, `class_weight='balanced_subsample'`
  - XGBoost: `n_estimators=300`, `learning_rate=0.1`, `max_depth=6`, `scale_pos_weight` = negatives/positives in the training split (≈7.61), `eval_metric='logloss'`
- Exact numbers can differ slightly across library versions and operating systems (especially for tree ensembles and SHAP). Record your versions with `pip freeze`.

## Output

`results_final.json` contains: `cv_results`, `held_out_test_results`, `statistical_tests`, `shap_top10_by_model`, `shap_sample_size`, `fairness_results`, and `config`.

## Citation

If you use this code, please cite the paper (add the DOI after publication) and, if you archive this repository on Zenodo, the Zenodo DOI.

## License

Code is released under the MIT License (see `LICENSE`). The dataset is subject to its own license on Kaggle.
