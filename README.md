# Trace Distillation (TD)

A lightweight knowledge distillation method that transfers the trace of the correlation matrix (sum of squared features) from teacher to student.

## Idea

Instead of computing eigenvalues or singular values, this method uses the trace of the correlation matrix:

Trace(X^T X) = ||X||_F^2

This is a single scalar value per layer, making it extremely fast and computationally efficient.

## Formula

Trace(S^T S) = ||S||_F^2

L_TD = (Trace(S^T S) - Trace(T^T T))^2

L = (1-α) × L_TD + α × L_hard

## How to Run

```bash
pip install -r requirements.txt
cd distillation
python3 test_td.py
