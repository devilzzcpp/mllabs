from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA

data = pd.read_csv("folio_features.csv")
X = StandardScaler().fit_transform( data.filter(regex="^pixel_") )
y = data["class"].to_numpy()
print("Изображений:", len(data), "Классов:", len(np.unique(y)))
rows = []
assignments = []
settings = []

for k in sorted(set([5, 10, 20, len(np.unique(y))])):
    settings.extend( [ ("KMeans", str(k), KMeans(n_clusters=k, n_init=10, random_state=42)), ("Agglomerative", str(k), AgglomerativeClustering(n_clusters=k)), ] )

for eps in [1, 2, 4, 6, 8]:
    for minimum in [3, 5]:
        settings.append(("DBSCAN", f"eps={eps},min={minimum}", DBSCAN(eps=eps, min_samples=minimum)))
for name, params, model in settings:
    labels = model.fit_predict(X)
    valid = labels != -1
    count = len(set(labels[valid]))
    coverage = valid.mean()
    sil = ( silhouette_score(X[valid], labels[valid], sample_size=min(500, valid.sum()), random_state=42) if 1 < count < valid.sum() else np.nan )
    rows.append([name, params, count, coverage, sil, adjusted_rand_score(y, labels)])
    assignments.append(labels)
results = pd.DataFrame(rows, columns=["algorithm", "parameters", "clusters", "coverage", "silhouette", "ARI"])
results.to_csv("experiments.csv", index=False)
print(results.to_string(index=False))

eligible = results[ (results.coverage >= 0.8) & results.silhouette.notna() ]
if eligible.empty:
    raise RuntimeError("Нет подходящего разбиения")
best = eligible.silhouette.idxmax()
print("Лучший по silhouette при покрытии >=80%:", results.loc[best].to_dict())
projection = PCA(n_components=2, random_state=42).fit_transform( X )
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, name in zip(axes, ["KMeans", "Agglomerative", "DBSCAN"]):
    candidates = results[(results.algorithm == name) & results.silhouette.notna()]
    if candidates.empty:
        ax.set_title(name + ": нет допустимых кластеров")
        continue
    idx = candidates.silhouette.idxmax()
    ax.scatter(projection[:, 0], projection[:, 1], c=assignments[idx], s=10, cmap="tab20")
    ax.set_title(name + " " + results.loc[idx, "parameters"])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
plt.tight_layout()
plt.savefig("clusters.png", dpi=150)
plt.show()
results.plot.bar(x="parameters", y="silhouette", figsize=(12, 5), legend=False)
plt.ylabel("Silhouette")
plt.tight_layout()
plt.savefig("comparison.png")
plt.show()
data.assign(cluster=assignments[best]).to_csv("clusters.csv", index=False)
print("Silhouette оценивает компактность, ARI — сходство с видами растений. Высокий silhouette не гарантирует распознавание видов. PCA нужен только для рисунка; кластеризация выполнена в 64 измерениях. Шум DBSCAN имеет метку -1.")
