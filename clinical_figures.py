"""Графики состава выборки, пропусков, ЧСС и ошибок внешней проверки."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from site_sections import names, records, OUT

ROOT = Path(__file__).resolve().parent
try:
    FONT = ImageFont.truetype("arial.ttf", 28)
except OSError:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 28)

BLUE = "#255979"
RUST = "#a34629"


def canvas(title):
    img = Image.new("RGB", (1320, 360), "white")
    draw = ImageDraw.Draw(img)
    draw.text((10, 4), title, font=FONT, fill="black")
    return img, draw


def matrix(filename, title, labels, values, vmax, percentages=True):
    img, draw = canvas(title)
    width = 1050 / len(labels)
    for j, label in enumerate(labels):
        draw.text((245+(j+.5)*width, 74), label, font=FONT, fill="black", anchor="mm")
    for i, (site, row) in enumerate(zip(names.values(), values)):
        y = 104 + i*60
        draw.text((10,y+25),site,font=FONT,fill="black",anchor="lm")
        for j, v in enumerate(row):
            x = 245+j*width
            shade = min(1,v/vmax)
            rgb = tuple(round(a+(b-a)*shade) for a,b in zip((240,245,248),(31,77,104)))
            draw.rectangle((x,y,x+width-4,y+50),fill=rgb)
            label = (f"{v:.1f} %".replace(".",",") if percentages else str(v))
            draw.text((x+width/2,y+25),label,font=FONT,fill="white" if shade>.59 else "black",anchor="mm")
    img.save(OUT/filename)


def build():
    audit = {r["site"]:r for r in records("site_audit.csv")}
    img, draw = canvas("Доля записей с положительной меткой, %")
    for i,(site,name) in enumerate(names.items()):
        row = audit[site]
        n,k = int(row["n"]),int(row["positive"])
        y = 70+i*73
        draw.text((10,y+20),name,font=FONT,fill="black",anchor="lm")
        draw.rectangle((240,y,1000,y+40),fill="#e1e8ec")
        draw.rectangle((240,y,240+760*k/n,y+40),fill=BLUE)
        draw.text((1020,y+20),f"{100*k/n:.1f} %  ({k}/{n})".replace(".",","),font=FONT,fill="black",anchor="lm")
    img.save(OUT/"cohorts.png")
    keys = ["trestbps","chol","thalach","exang","oldpeak"]
    matrix("missing.png","Доля записей без измерения, %",["Давление","Холестерин","Макс. ЧСС","Стенокардия","Сдвиг ST"],
           [[100*int(audit[s][k])/int(audit[s]["n"]) for k in keys] for s in names],100)

    with (ROOT/"data/multicenter.csv").open() as f:
        rows = list(csv.DictReader(f))
    img, draw = canvas("Максимальная ЧСС при нагрузке, уд/мин")
    px = lambda v: 250+(v-60)*6.7
    for rate in range(60,211,30):
        x=px(rate)
        draw.line((x,65,x,308),fill="#d9e2e7",width=2)
        draw.text((x,326),str(rate),font=FONT,fill="black",anchor="mm")
    for i,(site,name) in enumerate(names.items()):
        rates=[float(r["thalach"]) for r in rows if r["site"]==site and r["thalach"]]
        lo,q1,med,q3,hi=np.percentile(rates,[10,25,50,75,90])
        y=82+i*66
        draw.text((10,y),name,font=FONT,fill="black",anchor="lm")
        draw.line((px(lo),y,px(hi),y),fill=BLUE,width=4)
        draw.rectangle((px(q1),y-13,px(q3),y+13),fill="#a9c7d7")
        draw.line((px(med),y-17,px(med),y+17),fill=RUST,width=6)
    img.save(OUT/"pulse_distribution.png")

    predictions=records("external_predictions.csv")
    counts=[]
    for site in names:
        sample=[r for r in predictions if r["site"]==site and r["model"]=="MLP" and r["inputs"]=="7"]
        counts.append([sum(int(r["observed"])==actual and (float(r["score"])>=.5)==pred for r in sample)
                       for actual,pred in [(1,1),(1,0),(0,1),(0,0)]])
    matrix("classification.png","Число пациентов при пороге модели 0,5",
           ["Верно «+»","Пропуск болезни","Ложная тревога","Верно «−»"],counts,max(map(max,counts)),False)


if __name__ == "__main__":
    build()
