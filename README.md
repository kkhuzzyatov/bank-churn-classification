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
