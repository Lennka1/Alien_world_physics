import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads" / "alien-physics-2027.zip"
with ZipFile(path) as z:
    train = pd.read_csv(z.open("train.csv"))
    test = pd.read_csv(z.open("test.csv"))
    days = pd.read_csv(z.open("simulations.csv")).set_index("sim_id").day
    sample = pd.read_csv(z.open("sample_submission.csv"))

keys = ["sim_id", "particle_id", "step"]
train = train.sort_values(keys)
test = test.sort_values(keys)
p = train[["x", "y"]].to_numpy().reshape(-1, 80, 2)
q = test[["x", "y"]].to_numpy().reshape(-1, 30, 2)
particles = test.iloc[::30]
valid = train.iloc[::80].sim_id.map(days).to_numpy() >= 100

def features(a, h):
    pos = a[:, 29]
    v = (pos - a[:, 24]) / 5
    old = (a[:, 24] - a[:, 14]) / 10
    turn = v[:, ::-1] * [-1, 1]
    cols = [pos - 5, v, old, turn, a[:, 28] - a[:, 25]]
    for k in [0.5, 0.8, 1, 1.2]:
        end = pos + v * h * k
        cols.append(10 - abs(end % 20 - 10) - pos)
    return np.stack(cols, axis=-1).reshape(len(a) * 2, -1)

def predict(mask, a, step):
    h = min(step, 79) - 29
    x = features(p[mask], h)
    y = (p[mask, 29 + h] - p[mask, 29]).ravel()
    w = np.linalg.lstsq(x, y, rcond=None)[0]
    delta = (features(a, h) @ w).reshape(-1, 2)
    extra = max(0, step - 79)
    return np.clip(a[:, 29] + delta * (1 + extra / 200) + (5 - a[:, 29]) * extra / 300, 0, 10)

result = {}
for step in [40, 50, 60, 75, 90, 110]:
    if step < 80:
        pred = predict(~valid, p[valid, :30], step)
        print(step, np.sqrt(np.mean((pred - p[valid, step]) ** 2)))
    pred = predict(slice(None), q, step)
    for row, xy in zip(particles.itertuples(), pred):
        for axis, value in zip("xy", xy):
            result[f"{row.sim_id}_p{row.particle_id:02d}_s{step:03d}_{axis}"] = value

sample["value"] = sample.id.map(result)
assert len(result) == len(sample) and sample.value.between(0, 10).all()
sample.to_csv(Path(__file__).with_name("submission.csv"), index=False, float_format="%.6f")
