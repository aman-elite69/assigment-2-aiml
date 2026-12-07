"""Q2 Part A: Linear Regression on the Boston Housing dataset."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# 1. Load data. load_boston() was removed from scikit-learn (1.2+), so use OpenML,
#    and fall back to the original source if OpenML fails.
def load_boston_df():
    try:
        df = fetch_openml(name="boston", version=1, as_frame=True).frame
        return df.astype(float)
    except Exception as e:
        print("OpenML failed (%s). Trying original source..." % e)
        url = "http://lib.stat.cmu.edu/datasets/boston"
        raw = pd.read_csv(url, sep=r"\s+", skiprows=22, header=None)
        data = np.hstack([raw.values[::2, :], raw.values[1::2, :2]])
        target = raw.values[1::2, 2]
        cols = ["CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS",
                "RAD", "TAX", "PTRATIO", "B", "LSTAT"]
        df = pd.DataFrame(data, columns=cols)
        df["MEDV"] = target
        return df


df = load_boston_df()
print("Shape:", df.shape)
print(df.head(), "\n")

# 2. Preprocessing: check for missing values, scale features
print("Missing values per column:\n", df.isnull().sum().to_string(), "\n")
df = df.dropna()

# 3. Features and target (MEDV = median house value in $1000s)
X = df.drop(columns="MEDV")
y = df["MEDV"]

# 4. Train/test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler().fit(X_train)  # fit on train only, to avoid data leakage
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

# 5. Train
model = LinearRegression().fit(X_train_s, y_train)

# 6. Predict
y_pred = model.predict(X_test_s)
print("First 10 predictions vs actual:")
print(pd.DataFrame({"Actual": y_test.values[:10], "Predicted": y_pred[:10].round(2)}), "\n")

# 7. Evaluate
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
print(f"MAE  = {mae:.3f}")
print(f"MSE  = {mse:.3f}")
print(f"RMSE = {np.sqrt(mse):.3f}")
print(f"R2   = {r2_score(y_test, y_pred):.3f}  (train R2 = {model.score(X_train_s, y_train):.3f})")

coef = pd.Series(model.coef_, index=X.columns).sort_values()
print("\nCoefficients (features are scaled, so sizes are comparable):\n", coef.round(2).to_string())

# Plots
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].scatter(y_test, y_pred, alpha=0.7)
ax[0].plot([y.min(), y.max()], [y.min(), y.max()], "r--")
ax[0].set_xlabel("Actual MEDV"); ax[0].set_ylabel("Predicted MEDV"); ax[0].set_title("Actual vs Predicted")
ax[1].scatter(y_pred, y_test - y_pred, alpha=0.7)
ax[1].axhline(0, color="r", ls="--")
ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("Residual"); ax[1].set_title("Residuals")
coef.plot.barh(ax=ax[2]); ax[2].set_title("Coefficients")
plt.tight_layout()
plt.savefig("outputs/q2a_linear_regression.png", dpi=150)
plt.show()

print("""
Observations:
- Read the R2 above: it is the share of price variation the linear model explains (the rest is non-linear or missing features).
- Check the coefficient bar chart: the features with the largest bars (often LSTAT and RM) drive the predictions.
- The residual plot has a curve shape and high-price errors, meaning the true relationship is partly non-linear.
- Prices are capped at 50, which makes the top-end predictions less reliable.
""")
