"""Парный стратифицированный бутстрэп разности AUC персептрона."""
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from multicenter import OUT, HASHES, save

NAMES = ["Кливленд", "Венгрия", "Швейцария", "Лонг-Бич"]
with (OUT / "external_predictions.csv").open() as stream:
    rows = list(csv.DictReader(stream))
intervals = []
rng = np.random.default_rng(2026)
for site in HASHES:
    subset = [r for r in rows if r["site"] == site and r["model"] == "MLP"]
    def score_matrix(width):
        sample = sorted((r for r in subset if int(r["inputs"]) == width), key=lambda r:int(r["source_row"]))
        scores = np.array([float(r["score"]) for r in sample])
        labels = np.array([int(r["observed"]) for r in sample])
        diff = scores[labels==1,None] - scores[labels==0]
        return (diff>0).astype(float) + .5*(diff==0)
    change = score_matrix(7) - score_matrix(5)
    n,m = change.shape
    samples = [change[np.ix_(rng.integers(n,size=n),rng.integers(m,size=m))].mean() for _ in range(2000)]
    lo,hi = np.quantile(samples,[.025,.975])
    intervals.append(dict(site=site,delta=change.mean(),low=lo,high=hi))
save(OUT / "auc_change.csv", intervals)
img = Image.new("RGB",(1050,430),"white")
draw = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype("arial.ttf",26)
except OSError:
    font = ImageFont.truetype("DejaVuSans.ttf",26)
def px(value):
    return int(500+1900*value)
draw.text((30,10),"Изменение AUC после добавления двух признаков",font=font,fill="black")
for tick in [-.1,0,.1,.2]:
    x = px(tick)
    draw.line((x,65,x,335),fill="#909090" if tick==0 else "#dedede",width=2)
    draw.text((x,345),f"{tick:.1f}".replace(".",","),anchor="mt",font=font,fill="black")
for i,(label,r) in enumerate(zip(NAMES,intervals)):
    y = 90+i*74
    draw.text((25,y),label,anchor="lm",font=font,fill="black")
    draw.line((px(r["low"]),y,px(r["high"]),y),fill="#225578",width=5)
    x = px(r["delta"])
    draw.ellipse((x-8,y-8,x+8,y+8),fill="#15354b")
draw.text((525,408),"Точка — оценка, отрезок — 95%-й интервал",anchor="mm",font=font,fill="black")
img.save(OUT/"auc_change.png")
