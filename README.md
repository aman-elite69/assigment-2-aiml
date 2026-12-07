# ML Assignment 2: Regression, Classification, Clustering, Neural Networks

| File | Question |
|------|----------|
| `q1_locally_weighted_regression.py` | Q1: LWR with several tau values (synthetic noisy sine data) |
| `q2a_linear_regression_boston.py` | Q2A: Linear Regression, Boston Housing (OpenML) |
| `q2b_polynomial_regression_autompg.py` | Q2B: Polynomial Regression, Auto MPG |
| `q3_decision_tree.py` | Q3: Decision Tree, Breast Cancer |
| `q4_naive_bayes_olivetti.py` | Q4: Gaussian Naive Bayes, Olivetti Faces |
| `q5_kmeans_breast_cancer.py` | Q5: K-Means (k=2), Breast Cancer |
| `q6_word_embeddings.py` | Q6: Skip-gram word embeddings from scratch (NumPy) |

## Run
```bash
pip install -r requirements.txt
mkdir outputs
python q1_locally_weighted_regression.py   # same for the others
```
Q2A, Q2B and Q4 download their datasets on first run (internet needed). Plots are saved in `outputs/`.
