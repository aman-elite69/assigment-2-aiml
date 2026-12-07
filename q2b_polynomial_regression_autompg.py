"""Q2 Part B: Polynomial Regression on the Auto MPG dataset."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# 1. Load data (seaborn copy first, UCI as backup)
def load_auto_mpg():
    try:
        import seaborn as sns
        return sns.load_dataset("mpg")
    except Exception as e:
        print("seaborn load failed (%s). Trying UCI..." % e)
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
        cols = ["mpg", "cylinders", "displacement", "horsepower", "weight",
                "acceleration", "model_year", "origin", "name"]
        return pd.read_csv(url, names=cols, na_values="?", comment="\t", sep=r"\s+")


df = load_auto_mpg()
print("Shape:", df.shape)
print(df.head(), "\n")

# 2. Missing values + feature selection
print("Missing values:\n", df.isnull().sum()[df.isnull().sum() > 0].to_string(), "\n")
df = df.dropna(subset=["mpg"])  # target must exist
features = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
X, y = df[features], df["mpg"]
# Missing horsepower is filled with the median inside the pipeline (fit on train only)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


def build(degree):
    # 3-4. Scale -> polynomial features -> linear regression
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PolynomialFeatures(degree, include_bias=False), LinearRegression())


# 4-6. Train and evaluate degrees 1 (plain linear), 2 and 3
results = {}
print(f"{'Degree':<8}{'Features':>9}{'MAE':>8}{'MSE':>8}{'Test R2':>9}{'Train R2':>10}")
for d in [1, 2, 3]:
    m = build(d).fit(X_train, y_train)
    p = m.predict(X_test)
    results[d] = (m, p)
    n_feat = m.named_steps["polynomialfeatures"].n_output_features_
    print(f"{d:<8}{n_feat:>9}{mean_absolute_error(y_test, p):>8.2f}{mean_squared_error(y_test, p):>8.2f}"
          f"{r2_score(y_test, p):>9.3f}{m.score(X_train, y_train):>10.3f}")

best_deg = max(results, key=lambda d: r2_score(y_test, results[d][1]))
print("\nBest degree on test R2:", best_deg)
print("\nFirst 10 predictions (degree 2):")
print(pd.DataFrame({"Actual": y_test.values[:10], "Predicted": results[2][1][:10].round(2)}))

# 7. Visualization
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
# Left: single feature (weight) vs mpg, to SEE the curves
Xw_tr, Xw_te = X_train[["weight"]], X_test[["weight"]]
grid = pd.DataFrame({"weight": np.linspace(df["weight"].min(), df["weight"].max(), 200)})
ax[0].scatter(df["weight"], df["mpg"], s=12, alpha=0.4, label="Data")
for d, c in zip([1, 2, 3], ["red", "green", "purple"]):
    m = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False), LinearRegression())
    m.fit(Xw_tr, y_train)
    ax[0].plot(grid["weight"], m.predict(grid), c, lw=2,
               label=f"Degree {d} (R2={r2_score(y_test, m.predict(Xw_te)):.2f})")
ax[0].set_xlabel("weight"); ax[0].set_ylabel("mpg"); ax[0].legend(); ax[0].set_title("Weight vs MPG (single feature)")
# Right: actual vs predicted for all features
for d, c in zip([1, 2, 3], ["red", "green", "purple"]):
    ax[1].scatter(y_test, results[d][1], s=15, alpha=0.5, c=c, label=f"Degree {d}")
ax[1].plot([y.min(), y.max()], [y.min(), y.max()], "k--")
ax[1].set_xlabel("Actual MPG"); ax[1].set_ylabel("Predicted MPG"); ax[1].legend()
ax[1].set_title("Actual vs Predicted (all features)")
plt.tight_layout()
plt.savefig("outputs/q2b_polynomial_regression.png", dpi=150)
plt.show()

print("\nObservations:")
print(f"- Best degree on test R2: {best_deg}.")
tr = {d: results[d][0].score(X_train, y_train) for d in results}
te = {d: r2_score(y_test, results[d][1]) for d in results}
if te[2] > te[1]:
    print("- Degree 2 beats the straight line: fuel efficiency falls with weight in a curve, not a line.")
else:
    print("- The straight line is as good as degree 2 on this split: extra curvature did not help here.")
if tr[3] - te[3] > 0.05:
    print(f"- Degree 3 overfits: train R2 {tr[3]:.2f} vs test R2 {te[3]:.2f} (83 columns for ~300 rows).")
print("- Horsepower had a few missing values; they were filled with the median, fitted on training data only.")
