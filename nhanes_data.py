"""Сбор аналитической выборки NHANES из таблиц SAS Transport CDC."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/nhanes"
OUT = ROOT / "results/nhanes"
CYCLES = dict(G=2011, H=2013, I=2015, J=2017)
BASE = ["RIDAGEYR", "RIAGENDR"]
EXAM = ["INDFMPIR", "SMQ020", "DIQ010", "BMXBMI", "BMXWAIST", "BMXARMC",
        "SBP", "DBP", "BPXPLS"]
LAB = "LBXTC LBDHDD LBXGH LBXWBCSI LBXRBCSI LBXHGB LBXHCT LBXMCVSI LBXRDW LBXPLTSI LBXLYPCT LBXNEPCT".split()
MODULES = {"DEMO":BASE+["RIDSTATR","INDFMPIR"], "MCQ":["MCQ160C"],
           "SMQ":["SMQ020"],"DIQ":["DIQ010"],"BMX":EXAM[3:6],
           "BPX":["BPXPLS"]+[f"BPX{k}{i}" for k in ("SY","DI") for i in range(1,4)],
           "TCHOL":["LBXTC"],"HDL":["LBDHDD"],"GHB":["LBXGH"],"CBC":LAB[3:]}


def build(download=False):
    RAW.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    frames, manifest, flow = [], [], []
    manifest_path=OUT/"sources.csv"
    expected=(pd.read_csv(manifest_path).set_index("file").sha256.to_dict()
              if manifest_path.exists() else {})
    for cycle, year in CYCLES.items():
        tables = []
        for mod, cols in MODULES.items():
            name = f"{mod}_{cycle}.xpt"
            path = RAW/name
            url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}"
            if download:
                payload = urlopen(url, timeout=90).read()
                if not payload.startswith(b"HEADER RECORD"):
                    raise ValueError(url)
            else:
                payload=path.read_bytes()
            checksum=hashlib.sha256(payload).hexdigest()
            if name in expected and checksum != expected[name]:
                raise ValueError(f"Контрольная сумма изменилась: {name}")
            if download:
                temp=path.with_suffix(".part")
                temp.write_bytes(payload)
                temp.replace(path)
            df = pd.read_sas(path,format="xport").set_index("SEQN")
            if not df.index.is_unique:
                raise ValueError(f"Повтор идентификатора в {name}")
            tables.append(df[cols])
            manifest.append(dict(file=name,url=url,sha256=checksum))
        joined = tables[0]
        for table in tables[1:]:
            joined = joined.join(table,how="left",validate="one_to_one")
        adults = joined.loc[(joined.RIDAGEYR>=20)&(joined.RIDSTATR==2)]
        df = adults.loc[adults.MCQ160C.isin([1,2])].copy()
        df["target"] = (df.MCQ160C==1).astype(int)
        df["cycle"] = year
        for pressure,code in [("SBP","SY"),("DBP","DI")]:
            df[pressure] = df[[f"BPX{code}{i}" for i in range(1,4)]].mean(axis=1)
        df["SMQ020"] = df.SMQ020.map({1:1,2:0})
        df["DIQ010"] = df.DIQ010.map({1:1,2:0,3:0})
        df["RIAGENDR"] = df.RIAGENDR.map({1:1,2:0})
        flow.append(dict(year=year,interviewed=len(joined),adult_exam=len(adults),included=len(df),positive=int(df.target.sum())))
        frames.append(df[["cycle","target"]+BASE+EXAM+LAB])
    all_rows = pd.concat(frames,verify_integrity=True)
    all_rows.to_csv(ROOT/"data/nhanes_analysis.csv",index_label="SEQN")
    pd.DataFrame(manifest).to_csv(OUT/"sources.csv",index=False)
    pd.DataFrame(flow).to_csv(OUT/"flow.csv",index=False)
    return all_rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download",action="store_true")
    build(parser.parse_args().download)

