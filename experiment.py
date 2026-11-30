"""Воспроизводимый эксперимент с двумя нейросетями и замораживанием ЧСС."""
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


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def metrics(ids, scores):
    labels = y[ids]
    diff = scores[labels == 1, None] - scores[labels == 0]
    return dict(auc=float((diff > 0).mean() + .5*(diff == 0).mean()),
                accuracy=float(((scores >= .5) == labels).mean()),
                loss=float(-np.mean(labels*np.log(scores)+(1-labels)*np.log1p(-scores))))


def fit(kind):
    init = np.random.default_rng(7)
    weights = init.normal(0, .3, (5, 12))
    bias = np.zeros(12)
    out = init.normal(0, .2, 12)
    offset = 0.
    centers = x[init.choice(train, 12, replace=False)]
    def hidden(a):
        if kind == "MLP":
            return np.tanh(a @ weights + bias)
        return np.exp(-((a[:, None] - centers)**2).sum(2) / 5)
    best_loss = np.inf
    for epoch in range(1, 2001):
        h = hidden(x[train])
        error = (sigmoid(h @ out + offset) - y[train]) / len(train)
        if kind == "MLP":
            delta = error[:, None]*out*(1-h*h)
            weights -= .1*(x[train].T @ delta)
            bias -= .1*delta.sum(0)
        out -= .1*(h.T @ error)
        offset -= .1*error.sum()
        if epoch % 10 == 0:
            loss = metrics(val, sigmoid(hidden(x[val]) @ out + offset))["loss"]
            if loss < best_loss:
                best_loss = loss
                best = weights.copy(), bias.copy(), out.copy(), offset, epoch
    weights, bias, out, offset, epoch = best
    def predict(a):
        return sigmoid(hidden(a) @ out + offset)
    return predict, dict(epoch=epoch, validation=metrics(val,predict(x[val])), test=metrics(test,predict(x[test])))


results = {}
models = {}
for name in ["MLP", "RBF"]:
    models[name], results[name] = fit(name)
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
