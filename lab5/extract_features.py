from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np
import sys

root = Path(sys.argv[1])
rows = []

for p in sorted(root.rglob("*")):
    if p.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue
    with Image.open(p) as im:
        a = ( np.asarray(im.convert("L").resize((8, 8), Image.Resampling.LANCZOS), dtype=float).ravel() / 255 )
    rows.append([p.parent.name, p.name, *a])
df = pd.DataFrame(rows, columns=["class", "file"] + [f"pixel_{i}" for i in range(64)])
assert len(df) > 100
df.to_csv(Path(__file__).resolve().parent / "folio_features.csv", index=False)
print("Folio:", df.shape, "classes:", df["class"].nunique())
