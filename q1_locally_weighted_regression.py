"""Q1: Locally Weighted Regression (LWR) with different bandwidths (tau)."""
import numpy as np
import matplotlib.pyplot as plt

# 1-2. Dataset: noisy sine wave (numerical, non-linear, so a straight line fails)
np.random.seed(42)
x = np.sort(np.random.uniform(0, 2 * np.pi, 100))
y = np.sin(x) + np.random.normal(0, 0.2, x.shape)
X = np.c_[np.ones_like(x), x]  # add bias column
print("Samples:", len(x), "| x range: [%.2f, %.2f]" % (x.min(), x.max()))


# 3. LWR: for each query point, fit a weighted straight line
def lwr_predict(x_query, X, y, tau):
    # weight of each training point drops with distance from the query point
    w = np.exp(-((X[:, 1] - x_query) ** 2) / (2 * tau ** 2))
    W = np.diag(w)
    A = X.T @ W @ X + 1e-8 * np.eye(2)  # tiny term avoids singular matrix
    theta = np.linalg.solve(A, X.T @ W @ y)
    return theta[0] + theta[1] * x_query


# 4. Predict on a smooth grid of input points
x_grid = np.linspace(0, 2 * np.pi, 200)

# 5. Different tau values
taus = [0.05, 0.2, 0.5, 2.0]
preds = {}
print("\nTau vs training error:")
for tau in taus:
    preds[tau] = np.array([lwr_predict(q, X, y, tau) for q in x_grid])
    train_pred = np.array([lwr_predict(q, X, y, tau) for q in x])
    print(f"  tau = {tau:<5} -> MSE = {np.mean((y - train_pred) ** 2):.4f}")

# 6. Plots
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
for ax, tau in zip(axes.ravel(), taus):
    ax.scatter(x, y, s=15, alpha=0.6, label="Data")
    ax.plot(x_grid, preds[tau], "r", lw=2, label=f"LWR (tau={tau})")
    ax.plot(x_grid, np.sin(x_grid), "g--", lw=1, label="True sin(x)")
    ax.set_title(f"tau = {tau}")
    ax.legend(loc="upper right")
plt.suptitle("Locally Weighted Regression for different tau")
plt.tight_layout()
plt.savefig("outputs/q1_lwr_tau_comparison.png", dpi=150)
plt.show()

plt.figure(figsize=(9, 5))
plt.scatter(x, y, s=15, alpha=0.5, label="Data")
for tau in taus:
    plt.plot(x_grid, preds[tau], label=f"tau={tau}")
plt.legend()
plt.title("All LWR curves together")
plt.savefig("outputs/q1_lwr_all_curves.png", dpi=150)
plt.show()

# 7. Analysis
print("""
Analysis:
- Very small tau (0.05): only a few nearby points get weight. The curve follows the noise
  (overfitting, low bias, high variance), and the training error is the lowest.
- Medium tau (0.2-0.5): the curve follows the sine shape and ignores most noise (good fit).
- Large tau (2.0): almost all points get similar weight, so LWR behaves like one straight
  line (underfitting, high bias). It cannot follow the curve.
- Tau controls the bias-variance trade-off. A lower training error does not mean a better
  model: tau = 0.05 has the lowest error but the worst generalization.
""")
