from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from sklearn.dummy import DummyClassifier

target = pd.read_csv("data/dataset/MovementAAL_target.csv").to_numpy()
groups = pd.read_csv("data/groups/MovementAAL_DatasetGroup.csv").to_numpy()
group_by_id = dict(groups)
features = []
labels = []
split = []

for seq, label in target:
    values = pd.read_csv(f"data/dataset/MovementAAL_RSS_{seq}.csv").to_numpy()
    features.append(np.concatenate([values.mean(0), values.std(0), values.min(0), values.max(0), values[0], values[-1]]))
    labels.append(label)
    split.append(group_by_id[seq])
X = np.asarray(features)
y = np.asarray(labels)
split = np.asarray(split)
train = split == 1
val = split == 2
test = split == 3
print("Размеры:", train.sum(), val.sum(), test.sum(), "Признаков:", X.shape[1])
baseline = DummyClassifier(strategy="most_frequent").fit(X[train], y[train])
print("Baseline test:", baseline.score(X[test], y[test]))

rows = []
models = []


for eta in [0.001, 0.01, 0.1]:
    for alpha in [0.0001, 0.01, 0.1]:
        model = make_pipeline(StandardScaler(), Perceptron(eta0=eta, alpha=alpha, penalty="l2", random_state=42, max_iter=2000))
        model.fit(X[train], y[train])
        models.append(model)
        rows.append(["Perceptron", eta, alpha, "sgd", model.score(X[train], y[train]), model.score(X[val], y[val])])


for solver in ["adam", "sgd", "lbfgs"]:
    for eta in [0.001, 0.01]:
        for alpha in [0.0001, 0.01]:
            model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(16,), solver=solver, learning_rate_init=eta, alpha=alpha, max_iter=1500, random_state=42))
            model.fit(X[train], y[train])
            models.append(model)
            rows.append(["MLP", eta, alpha, solver, model.score(X[train], y[train]), model.score(X[val], y[val])])
results = pd.DataFrame(rows, columns=["model", "eta", "alpha", "solver", "train_accuracy", "validation_accuracy"])
results.to_csv("experiments.csv", index=False)
print(results.to_string(index=False))
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(results.index, results.train_accuracy, "o-", label="train")
ax.plot(results.index, results.validation_accuracy, "o-", label="validation")
ax.set(xlabel="Номер эксперимента (см. experiments.csv)", ylabel="Accuracy")
ax.legend()
ax.grid()
plt.tight_layout()
plt.savefig("experiments.png")
plt.show()

summary = []

for name in ["Perceptron", "MLP"]:
    idx = results[results.model == name].validation_accuracy.idxmax()
    model = models[idx]
    prediction = model.predict(X[test])
    print(name, results.loc[idx].to_dict())
    print(classification_report(y[test], prediction, zero_division=0))
    summary.append([name, accuracy_score(y[test], prediction), f1_score(y[test], prediction, zero_division=0)])
    ConfusionMatrixDisplay.from_predictions(y[test], prediction)
    plt.title(name)
    plt.savefig(name + "_confusion.png")
    plt.show()
summary = pd.DataFrame(summary, columns=["model", "test_accuracy", "test_f1"])
summary.to_csv("results.csv", index=False)
print(summary.to_string(index=False))
print("Вывод: сравнивайте итог с baseline. Результат относится к переносу между помещениями; выборка небольшая. learning_rate_init у lbfgs не используется: повторные строки служат контролем.")
