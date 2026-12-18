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
### 4. Threshold Optimization

`train_2.py`

The fixed classification threshold was replaced with an optimized threshold. Grid search was performed over the range `[-1, 2)` with a step of `0.01` to maximize training accuracy.

```python
PredictedExited = int(Score >= threshold)
```

- Optimal threshold: **0.65**
- Training accuracy: **81.81% (+15.57 pp)**
### 5. Categorical Feature Integration

`train_3.py`

`Geography` and `Gender` were transformed using one-hot encoding. Their standardized values and correlation coefficients were used to calculate a separate categorical score.

```python
Score = NumericScore + alpha * CategoricalScore
```

A two-dimensional grid search was performed to jointly optimize the categorical weighting coefficient and classification threshold.

- Optimal alpha: **0.40**
- Optimal threshold: **0.71**
- Training accuracy: **82.39% (+0.58 pp)**

## Experimental Results

| Version | Methodology | Training accuracy | Improvement |
|---|---|---:|---:|
| Baseline | Majority-class prediction | 78.82% | — |
| V0 | Correlation-based classifier | 21.18% | — |
| V1 | Feature standardization | 66.24% | +45.06 pp |
| V2 | Threshold optimization | 81.81% | +15.57 pp |
| V3 | Categorical feature integration | 82.39% | +0.58 pp |
