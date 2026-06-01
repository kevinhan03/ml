# Fashion Return Prediction

Colab-based machine learning project for predicting return likelihood in an online fashion shopping mall.

Project topic:

> Reduce return costs and improve operations by predicting which fashion orders are likely to be returned.

## Goal

The notebook builds a classification model that predicts whether an order or item will be returned. It also turns model scores into practical operating actions, such as identifying high-risk orders and estimating potential return-cost savings.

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
7. Random Forest comparison model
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

Run the local step 5 feature/model artifact generation:

```powershell
python -m src.asos_step5
```

No API keys are required.
