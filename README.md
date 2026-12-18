# Bank Customer Churn Prediction

## Overview

This project implements a custom correlation-based classification model for the [Kaggle Playground Series S4E1](https://www.kaggle.com/competitions/playground-series-s4e1) competition.

The objective is to predict whether a customer will remain with the bank or close their account.

## Model Development

### 1. Numerical Feature Analysis

`numeric_relationships_investigation.py`

Pearson correlation coefficients were calculated between numerical features and the target variable (`Exited`).

| Feature | Correlation |
|---|---:|
| Age | 0.340768 |
| NumOfProducts | -0.214554 |
| IsActiveMember | -0.210237 |
| Balance | 0.129743 |
| CreditScore | -0.027383 |
| HasCrCard | -0.022141 |
| Tenure | -0.019565 |
| EstimatedSalary | 0.018827 |

These coefficients were used as initial feature weights.
### 2. Initial Classifier

`train_0.py`

The initial model calculated a weighted sum of numerical features using their correlation coefficients.

```python
Score = sum(feature * weight for feature, weight in pairs)
PredictedExited = int(Score >= 0)
```

**Training accuracy: 21.18%**
### 3. Feature Standardization

`train_1.py`

Z-score standardization was introduced to make numerical feature scales comparable.

```python
NormalizedFeature = (feature - mean) / std
Score += NormalizedFeature * weight
```

**Training accuracy: 66.24% (+45.06 pp)**

## Experimental Results

| Version | Methodology | Training accuracy | Improvement |
|---|---|---:|---:|
| Baseline | Majority-class prediction | 78.82% | — |
| V0 | Correlation-based classifier | 21.18% | — |
| V1 | Feature standardization | 66.24% | +45.06 pp |
