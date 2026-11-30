"""Внешняя проверка в четырёх центрах UCI и сравнение наборов признаков."""
import argparse
import csv
import hashlib
from urllib.request import urlopen
import numpy as np
from models import fit
from parse_data import DATA, ROOT, URL, SHA256, FIELDS

HASHES = {
    "cleveland": SHA256,
    "hungarian": "d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796",
    "switzerland": "834a405ccf5b66ab4056bb77794adc8df0b7125186454c0a1d002d33c6c3b314",
    "va": "e7c93d8d0d2acdadfa4c5e8de768e2191e7f618b952e29623f1f0d5949ff6b8f",
}
OUT = ROOT / "results"


def save(path, records):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def read_sites(download):
    records = []
    for site, checksum in HASHES.items():
        path = DATA / f"processed.{site}.data"
        payload = urlopen(URL.replace("cleveland", site), timeout=30).read() if download else path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != checksum:
            raise ValueError(f"Контрольная сумма: {site}")
        if download:
            path.write_bytes(payload)
        for number, row in enumerate(csv.reader(payload.decode("ascii").splitlines()), 1):
            if not row:
                continue
            values = dict(zip(FIELDS, ["" if v.strip() == "?" else float(v) for v in row], strict=True))
            for field in ("chol", "trestbps", "thalach"):
                if values[field] == 0:
                    values[field] = ""
            records.append(dict(site=site, source_row=number, **values))
    save(DATA / "multicenter.csv", records)
    return records


def run(download=False):
    records = read_sites(download)
    result, audit, predictions = [], [], []
    y = np.array([int(r["num"] > 0) for r in records])
    sites = np.array([r["site"] for r in records])
    features = ["age", "sex", "trestbps", "chol", "thalach", "exang", "oldpeak"]
    raw = np.array([[r[k] if r[k] != "" else np.nan for k in features] for r in records])
    for site in HASHES:
        test = np.flatnonzero(sites == site)
        audit.append(dict(site=site, n=len(test), positive=y[test].sum(),
                          **dict(zip(features, np.isnan(raw[test]).sum(0)))))
        train, val = [], []
        rng = np.random.default_rng(42)
        for other in HASHES:
            if other == site:
                continue
            for label in (0, 1):
                ids = rng.permutation(np.flatnonzero((sites == other) & (y == label)))
                cut = round(.8 * len(ids))
                train.extend(ids[:cut])
                val.extend(ids[cut:])
        for width in (5, 7):
            a = raw[:, :width]
            filled = np.where(np.isnan(a), np.nanmedian(a[train], axis=0), a)
            x = (filled - filled[train].mean(0)) / filled[train].std(0)
            for name in ("MLP", "RBF"):
                predict, scores = fit(name, x, y, train, val, test)
                p = predict(x[test])
                tp = int(((p >= .5) & (y[test] == 1)).sum())
                tn = int(((p < .5) & (y[test] == 0)).sum())
                result.append(dict(site=site, inputs=width, model=name, train=len(train),
                                   validation=len(val), test=len(test), epoch=scores["epoch"],
                                   **scores["test"], sensitivity=tp/y[test].sum(),
                                   specificity=tn/(len(test)-y[test].sum())))
                predictions.extend(dict(site=site, source_row=records[i]["source_row"], inputs=width,
                                        model=name, observed=y[i], score=score) for i,score in zip(test,p))
    save(OUT / "external.csv", result)
    save(OUT / "site_audit.csv", audit)
    save(OUT / "external_predictions.csv", predictions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    run(cli.parse_args().download)
