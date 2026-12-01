"""Сверка выгрузок Нейросимулятора и оценка на фиксированном пороге."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))
from nhanes_study import evaluate


def main():
    rows = []
    for split in ("validation", "test"):
        expected = pd.read_excel(FOLDER / f"{split}_quick.xlsx")
        observed = pd.read_excel(FOLDER / f"{split}_results.xlsx")
        observed.columns = observed.columns.str.lower()
        if observed.shape != (len(expected), 25) or not np.allclose(observed.iloc[:, :24], expected):
            raise ValueError(f"{split}: выгрузка не соответствует входному файлу")
        labels = observed.d1.to_numpy()
        scores = observed.y1.to_numpy()
        if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
            raise ValueError(f"{split}: некорректные выходы сети")
        for threshold in (0.0787, 0.5):
            selected = scores >= threshold
            tp = int(labels[selected].sum())
            fp = int(selected.sum()) - tp
            fn = int(labels.sum()) - tp
            tn = len(labels) - tp - fp - fn
            rows.append(dict(split=split, threshold=threshold, n=len(labels),
                             tp=tp, fp=fp, fn=fn, tn=tn, **evaluate(labels, scores)))
    with (FOLDER / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
