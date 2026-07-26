# Stroke Prediction — ANN Binary Classification

## Overview
Trains an Artificial Neural Network (ANN) to predict stroke occurrence (`stroke`, 0/1)
from patient features. Built directly on `Breast_Cancer_Binary_Classification.ipynb`,
applied unchanged.

## Files
- `Stroke_Binary_Classification.ipynb` — the notebook
- `stroke.csv` — the dataset. **Must stay in the same folder as the notebook** — it's
  loaded with `pd.read_csv('stroke.csv')`.

## Dataset
- 9,722 rows, 11 columns, no missing values, no duplicate rows
- Features: `gender`, `age`, `hypertension`, `heart_disease`, `ever_married`, `work_type`,
  `Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status` — already numeric/scaled,
  no encoding needed
- Target: `stroke` — perfectly balanced, 4,861 vs 4,861

## Requirements
```
pip install tensorflow pandas numpy matplotlib seaborn scikit-learn
```

## How to run
1. Keep `stroke.csv` in the same folder as the notebook.
2. Run all cells top to bottom.

## Pipeline
1. Load data, inspect with `.info()`, check class balance (`value_counts` + bar chart)
2. Check for duplicate rows and missing values (heatmap)
3. Split into `X` and `y`, standardize `X` with `StandardScaler`
4. Train/test split 80/20, stratified on `y`
5. Build the model: `Dense(32, relu) → Dense(16, relu) → Dense(1, sigmoid)`
6. Compile: `loss='binary_crossentropy'`, `optimizer='adam'`, `metrics=['accuracy']`
7. Train: 100 epochs, batch size 64, `validation_split=0.2`
8. Plot accuracy/loss curves, evaluate on the test set
9. Predict at a 0.5 threshold, report classification report + confusion matrix
   (raw and normalized)

## Results
| Metric                        | Value       |
|--------------------------------|-------------|
| Test accuracy                  | ≈ 89.7%     |
| Precision / Recall — no stroke | 0.94 / 0.85 |
| Precision / Recall — stroke    | 0.86 / 0.95 |

Confusion matrix:
```
[[826 147]
 [ 53 919]]
```

No adaptation was needed here — `stroke.csv` was already fully numeric and scaled, so
the classification code from the breast cancer notebook was applied as-is.
