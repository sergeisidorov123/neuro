"""Построение графика из результатов замораживания."""
from pathlib import Path
import csv
from PIL import Image, ImageDraw, ImageFont

folder = Path(__file__).resolve().parent / "results"
with (folder / "curves.csv").open() as stream:
    values = [[float(v) for v in row.values()] for row in csv.DictReader(stream)]
canvas = Image.new("RGB", (1100, 575), "white")
draw = ImageDraw.Draw(canvas)
for name in ["arial.ttf", "DejaVuSans.ttf"]:
    try:
        font = ImageFont.truetype(name, 29)
        break
    except OSError:
        continue
else:
    raise RuntimeError("Установите Arial или DejaVu Sans")
def point(rate, score):
    return 85+(rate-125)*18, 445-(score-.3)*880
draw.text((35, 10), "Средняя оценка модели", fill="black", font=font)
for tick in range(3, 8):
    _, py = point(125,tick/10)
    draw.line((84, py, 815, py), fill="#cccccc", width=2)
    draw.text((64,py), f"0,{tick}", anchor="rm", fill="black", font=font)
for rate, *_ in values:
    px, _ = point(rate, .3)
    draw.text((px,480), str(int(rate)), anchor="mm", fill="black", font=font)
for col, label, color in [(1,"До 55 лет","#164e77"),(2,"55 лет и старше","#933c23")]:
    coords = [point(row[0], row[col]) for row in values]
    draw.line(coords, fill=color, width=5)
    for px, py in coords:
        draw.ellipse((px-5,py-5,px+5,py+5), fill=color)
    draw.text((830, coords[-1][1]), label, anchor="lm", fill=color, font=font)
draw.text((450,545), "Максимальная ЧСС, уд/мин", anchor="mm", fill="black", font=font)
canvas.save(folder / "freeze.png")
