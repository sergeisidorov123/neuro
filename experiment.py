"""Воспроизводимый эксперимент с двумя нейросетями и замораживанием ЧСС."""
from models import fit
import csv
import json
import numpy as np
from parse_data import ROOT, DATA, parse

parse()
rows = np.genfromtxt(DATA / "cleveland.csv", delimiter=",", names=True)
features = ["age", "sex", "trestbps", "chol", "thalach"]
raw = np.column_stack([rows[f] for f in features])
y = (rows["num"] > 0).astype(float)
rng = np.random.default_rng(42)
parts = [[], [], []]
for label in [0, 1]:
    indices = rng.permutation(np.flatnonzero(y == label))
    for part, ids in zip(parts, np.split(indices, [round(.6*len(indices)), round(.8*len(indices))])):
        part.extend(ids)
train, val, test = map(np.array, parts)
mean, scale = raw[train].mean(0), raw[train].std(0)
x = (raw - mean) / scale


results = {}
models = {}
for name in ["MLP", "RBF"]:
    models[name], results[name] = fit(name, x, y, train, val, test)
winner = min(results, key=lambda n: results[n]["validation"]["loss"])
groups = [train[raw[train, 0] < 55], train[raw[train, 0] >= 55]]
lo = max(np.quantile(raw[g, 4], .1) for g in groups)
hi = min(np.quantile(raw[g, 4], .9) for g in groups)
outdir = ROOT / "results"
outdir.mkdir(exist_ok=True)
with (outdir / "curves.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["heart_rate","age_under_55","age_55_plus"])
    for rate in range(int(np.ceil(lo/5))*5, int(hi)+1, 5):
        scores = []
        for g in groups:
            frozen = x[g].copy()
            frozen[:, 4] = (rate-mean[4])/scale[4]
            scores.append(models[winner](frozen).mean())
        writer.writerow([rate, *scores])
summary = dict(models=results, winner=winner, groups=list(map(len,groups)),
               classes=np.bincount(y.astype(int)).tolist(), split=list(map(len,parts)),
               missing={k:int(np.isnan(rows[k]).sum()) for k in rows.dtype.names},
               ranges={k:[float(rows[k].min()),float(rows[k].max())] for k in features},
               duplicate_rows=len(rows)-len(set(tuple(str(v) for v in r) for r in rows)))
(outdir / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))

