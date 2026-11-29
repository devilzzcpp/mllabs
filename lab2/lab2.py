from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

pd.set_option("display.precision", 6)

x1 = np.linspace(-np.pi, np.pi, 51)
x2 = np.linspace(-np.pi, np.pi, 51)
X1, X2 = np.meshgrid(x1, x2)
Y = np.cos(X1 + X2)
data = pd.DataFrame({"x1": X1.ravel(), "x2": X2.ravel(), "y": Y.ravel()})
data.to_csv("lab02_data.csv", index=False)
print("Количество строк:", len(data))
print(data.head())

data = pd.read_csv("lab02_data.csv")
section_x1 = data[np.isclose(data["x2"], 0)].sort_values( "x1" )
section_x2 = data[np.isclose(data["x1"], 0)].sort_values("x2")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
axes[0].scatter(section_x1["x1"], section_x1["y"], s=18)
axes[0].set(xlabel="$x_1$", ylabel="$y$", title="$y(x_1)$ при $x_2=0$")
axes[1].scatter(section_x2["x2"], section_x2["y"], s=18, color="darkorange")
axes[1].set(xlabel="$x_2$", ylabel="$y$", title="$y(x_2)$ при $x_1=0$")
for ax in axes:
    ax.grid(alpha=0.3)
fig.savefig("lab02_sections.png", dpi=160)
plt.show()

statistics = data.agg(["mean", "min", "max"])
print(statistics)
statistics.to_csv("lab02_statistics.csv", index_label="statistic")

mean_x1 = data["x1"].mean()
mean_x2 = data["x2"].mean()
mask = (data["x1"] < mean_x1) | ( data["x2"] < mean_x2 )
filtered = data.loc[mask].copy()
filtered.to_csv("lab02_filtered.csv", index=False)
print("Среднее x1:", mean_x1, "Среднее x2:", mean_x2)
print("Строк до фильтрации:", len(data))
print("Строк после фильтрации:", len(filtered))
print(filtered.head())

fig = plt.figure(figsize=(9, 6), constrained_layout=True)
ax = fig.add_subplot(111, projection="3d")
surface = ax.plot_surface(X1, X2, Y, cmap="viridis", alpha=0.95)
ax.set(xlabel="$x_1$", ylabel="$x_2$", zlabel="$y$", title=r"$y=\cos(x_1+x_2)$")
fig.colorbar(surface, ax=ax, shrink=0.65, label="$y$")
fig.savefig("lab02_surface.png", dpi=160)
plt.show()
