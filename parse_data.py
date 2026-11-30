"""Загрузка и разбор исходной таблицы UCI Cleveland."""
import argparse
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
SHA256 = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
FIELDS = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal num".split()


def parse(download=False):
    DATA.mkdir(exist_ok=True)
    raw = DATA / "processed.cleveland.data"
    payload = urlopen(URL, timeout=30).read() if download else raw.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Исходный файл отличается от использованной версии")
    rows = []
    for row in csv.reader(payload.decode("ascii").splitlines()):
        if len(row) != len(FIELDS):
            raise ValueError("Неверное число полей")
        rows.append(["" if v == "?" else float(v) for v in row])
    if download:
        raw.write_bytes(payload)
    with (DATA / "cleveland.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    parse(cli.parse_args().download)
