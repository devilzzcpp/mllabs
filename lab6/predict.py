import os

os.environ["KERAS_BACKEND"] = "torch"
import argparse
from pathlib import Path
import numpy as np
import keras
from PIL import Image, ImageOps

parser = argparse.ArgumentParser()
parser.add_argument("image", nargs="?", help="Изображение: светлая цифра на тёмном фоне")
parser.add_argument("--invert", action="store_true", help="Для тёмной цифры на светлом фоне")
args = parser.parse_args()
root = Path(__file__).resolve().parent
model = keras.models.load_model(root / "digits_cnn.keras")

if args.image:
    image = Image.open(args.image).convert("L")
    if args.invert:
        image = ImageOps.invert(image)
    x = ( np.asarray(image.resize((8, 8), Image.Resampling.LANCZOS), dtype="float32")[None, ..., None] / 255 )
    p = model.predict(x, verbose=0)[0]
    print("Цифра:", p.argmax(), "Оценка softmax:", p.max())
else:
    d = np.load(root / "digits_data.npz")
    ids = d["test"]
    p = model.predict(d["X"][ids], verbose=0).argmax(1)
    print("Accuracy на сохранённом тесте:", (p == d["y"][ids]).mean())
