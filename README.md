# Fashion Return Prediction

Colab-based machine learning project for predicting return likelihood in an online fashion shopping mall.

Project topic:

> Reduce return costs and improve operations by predicting which fashion orders are likely to be returned.

## Goal

The project builds classification models that predict whether an order or item will be returned. It compares multiple model families on the original dataset features after excluding direct return-history features, then turns model scores into practical operating actions such as identifying high-risk orders and estimating potential return-cost savings.

## Colab Notebook

Open this notebook in Google Colab:

```text
notebooks/fashion_return_prediction_colab.ipynb
```

The notebook covers:

1. Dataset loading
2. Basic EDA
3. Target column detection or manual target selection
4. Missing-value handling
5. Numeric and categorical preprocessing
6. Logistic Regression baseline
7. Decision Tree, MLP, Random Forest, and XGBoost comparison models
8. ROC-AUC, PR-AUC, F1, precision, recall, and confusion matrix
9. High-return-risk segment analysis
10. Simple cost-saving simulation
11. Model export with `joblib`

## Dataset

The current configured dataset path is:

```python
DATA_PATH = "data/raw/asos_return_prediction_interpretable.pkl"
TARGET_COLUMN = "isReturned"
```

In Colab, place the file here:

```text
MyDrive/ml/data/raw/asos_return_prediction_interpretable.pkl
```

If you use another dataset, update:

```python
DATA_PATH = "data/raw/your_dataset.csv"
TARGET_COLUMN = "your_return_target_column"
```

Recommended target format:

```text
0 = not returned
1 = returned
```

String targets such as `returned`, `not_returned`, `yes`, `no`, `true`, and `false` are also handled by the notebook.

## Local Setup

```powershell
cd C:\dev\ml
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Run the local model comparison on the original dataset features:

```powershell
python -m src.asos_step5
```

By default, the local script samples `200,000` train rows and `100,000` test rows for the model comparison. Use `0` to run each model on the full split:

```powershell
python -m src.asos_step5 --candidate-train-rows 0 --candidate-test-rows 0
```

The comparison output is saved to:

```text
results/asos_step5/model_comparison.csv
```

After model comparison, the script uses XGBoost as the final model because it balances ROC-AUC and PR-AUC with stronger F1/recall performance. It saves row-level test probabilities, defines high-risk rows as the top 30% by predicted return probability, records the implied probability cutoff, and creates SHAP summaries for high-risk rows.

```text
results/asos_step5/final_model_test_predictions.csv
results/asos_step5/xgboost_test_predictions.csv
results/asos_step5/high_risk_shap_summary.csv
results/asos_step5/high_risk_positive_shap_values.csv
```

No API keys are required.
