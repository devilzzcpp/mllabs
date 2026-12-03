from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)
import os

os.environ["KERAS_BACKEND"] = "torch"
import torch

torch.set_num_threads(2)
import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

keras.utils.set_random_seed(42)
digits = load_digits()
X = ( digits.images.astype("float32")[..., None] / 16 )
y = digits.target
train, rest = train_test_split( np.arange(len(y)), test_size=0.4, stratify=y, random_state=42, )
val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=42)
np.savez_compressed("digits_data.npz", X=X, y=y, train=train, val=val, test=test)
model = keras.Sequential( [ keras.layers.Input((8, 8, 1)), keras.layers.Conv2D(16, 3, padding="same", activation="relu"), keras.layers.MaxPooling2D(), keras.layers.Conv2D(32, 3, padding="same", activation="relu"), keras.layers.Flatten(), keras.layers.Dense(32, activation="relu"), keras.layers.Dense(10, activation="softmax"), ] )
model.compile( optimizer=keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"], )
model.summary()
history = model.fit( X[train], y[train], validation_data=(X[val], y[val]), epochs=40, batch_size=32, verbose=0, callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)], )
model.save("digits_cnn.keras")
pd.DataFrame(history.history).to_csv("history.csv", index=False)

loaded = keras.models.load_model("digits_cnn.keras")
probs = loaded.predict(X[test], verbose=0)
pred = probs.argmax(1)
assert np.allclose( probs, model.predict(X[test], verbose=0) )
print(classification_report(y[test], pred))
loss, accuracy = loaded.evaluate(X[test], y[test], verbose=0)
pd.DataFrame([{"test_loss": loss, "test_accuracy": accuracy, "epochs": len(history.history["loss"])}]).to_csv("results.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric in zip(axes, ["loss", "accuracy"]):
    ax.plot(history.history[metric], label="train")
    ax.plot(history.history["val_" + metric], label="validation")
    ax.set_title(metric)
    ax.legend()
    ax.grid()
plt.tight_layout()
plt.savefig("learning.png")
plt.show()
ConfusionMatrixDisplay.from_predictions(y[test], pred)
plt.savefig("confusion.png")
plt.show()
from PIL import Image

Image.fromarray((X[test[0], :, :, 0] * 255).astype("uint8")).resize((128, 128)).save("example.png")
print("Итоговая accuracy:", accuracy, "Эпох:", len(history.history["loss"]))
print("Softmax выдаёт оценки вероятностей 10 классов, argmax выбирает класс с максимальной оценкой. Сохранённая модель проверена повторной загрузкой.")
