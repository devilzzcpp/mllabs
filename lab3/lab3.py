from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error

data = pd.read_csv("power.csv")
assert data.notna().all().all()
X = data[["AT", "V", "AP", "RH"]].to_numpy()
y = data["PE"].to_numpy()
indices = np.random.default_rng(42).permutation(len(data))
a, b = ( int(0.6 * len(data)), int(0.8 * len(data)), )
train, val, test = ( indices[:a], indices[a:b], indices[b:], )
assert not set(train) & set(test)
print("Размеры train/validation/test:", len(train), len(val), len(test))


def score(model, ids):
    return r2_score(y[ids], model.predict(X[ids]))


linear = LinearRegression().fit(X[train], y[train])
print("Коэффициенты:", dict(zip(["AT", "V", "AP", "RH"], linear.coef_)))
print("Свободный член:", linear.intercept_)
print("R² test:", score(linear, test))
print("RMSE test, МВт:", np.sqrt(mean_squared_error(y[test], linear.predict(X[test]))))

models = {}
rows = []

for degree in range(1, 7):
    model = make_pipeline( StandardScaler(), PolynomialFeatures(degree, include_bias=False), LinearRegression(), )
    model.fit(X[train], y[train])
    models[degree] = model
    rows.append([degree, score(model, train), score(model, val), score(model, test)])
degrees = pd.DataFrame(rows, columns=["degree", "train", "validation", "test"])
print(degrees.to_string(index=False))
best_degree = int(degrees.loc[degrees.validation.idxmax(), "degree"])
degrees.to_csv("degrees.csv", index=False)
degrees.plot(x="degree", y=["train", "validation", "test"], marker="o", grid=True)
plt.ylabel("R²")
plt.title("Качество и степень полинома")
plt.savefig("degrees.png", dpi=150, bbox_inches="tight")
plt.show()
print("Степень по validation:", best_degree)

rows = []
ridge_models = {}

for alpha in np.logspace(-5, 5, 21):
    model = make_pipeline( StandardScaler(), PolynomialFeatures(best_degree, include_bias=False), StandardScaler(), Ridge(alpha=alpha), )
    model.fit(X[train], y[train])
    ridge_models[alpha] = model
    rows.append([alpha, score(model, train), score(model, val), score(model, test)])
regularization = pd.DataFrame(rows, columns=["alpha", "train", "validation", "test"])
best_alpha = float( regularization.loc[regularization.validation.idxmax(), "alpha"] )
print(regularization.to_string(index=False))
regularization.to_csv("regularization.csv", index=False)
regularization.plot(x="alpha", y=["train", "validation", "test"], logx=True, grid=True)
plt.ylabel("R²")
plt.title("Качество и регуляризация Ridge")
plt.savefig("regularization.png", dpi=150, bbox_inches="tight")
plt.show()
print("Alpha по validation:", best_alpha)
comparison = []
for name, model in [ ("Linear", linear), ("Polynomial", models[best_degree]), ("Ridge", ridge_models[best_alpha]), ]:
    comparison.append([name, score(model, test), np.sqrt(mean_squared_error(y[test], model.predict(X[test])))])
result = pd.DataFrame(comparison, columns=["model", "test_R2", "test_RMSE_MW"])
print(result.to_string(index=False))
result.to_csv("results.csv", index=False)
