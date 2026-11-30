"""Визуализация трёх проверяемых утверждений по итогам временного теста."""
import pandas as pd
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from nhanes_data import OUT,ROOT,BASE,EXAM,LAB
from nhanes_study import evaluate

def font(size):
    for file in ("arial.ttf","DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(file,size)
        except OSError:
            pass
    raise RuntimeError("Установите Arial или DejaVu Sans")

def panel(title):
    im=Image.new("RGB",(1200,490),"white")
    d=ImageDraw.Draw(im)
    d.text((24,12),title,font=font(31),fill="#193d54")
    return im,d

def label(d,xy,s,anchor="lm"):
    d.text(xy,s,anchor=anchor,font=font(25),fill="#182c38")

def fmt(x,n=1):
    return f"{x:.{n}f}".replace(".",",")

def run():
    im,d=panel("Прибавка ROC-AUC на тех же 5 249 участниках")
    def px(v): return int(520+12200*v)
    for v in [0,.01,.02,.03,.04,.05]:
        x=px(v)
        d.line((x,85,x,330),fill="#99aab3" if v==0 else "#dce4e7",width=2)
        label(d,(x,355),fmt(v,2),"mm")
    for j,r in pd.read_csv(OUT/"intervals.csv").iterrows():
        y=150+j*105
        label(d,(24,y),["Анкета и осмотр","Анализы крови"][j])
        d.line((px(r.low),y,px(r.high),y),fill="#26779b",width=7)
        x=px(r.delta)
        d.ellipse((x-10,y-10,x+10,y+10),fill="#143d51")
    label(d,(25,430),"Точка — разность AUC, отрезок — парный 95%-й бутстрэп-интервал.")
    im.save(OUT/"increments.png")
    df=pd.read_csv(ROOT/"data/nhanes_analysis.csv")
    test=df[df.cycle==2017].merge(pd.read_csv(OUT/"predictions.csv"),on=["SEQN","target"],validate="one_to_one")
    bins=test.groupby(pd.qcut(test.full_MLP,5),observed=True).agg(n=("target","size"),yes=("target","sum"),observed=("target","mean"),predicted=("full_MLP","mean"))
    bins.reset_index(drop=True).to_csv(OUT/"calibration.csv",index=False)
    im,d=panel("Доля участников с положительным ответом, %")
    for j,r in enumerate(bins.itertuples()):
        x=125+220*j
        for k,value,col in [(0,r.predicted,"#a6c6d5"),(1,r.observed,"#234e68")]:
            h=value*1520
            d.rectangle((x+55*k,350-h,x+48+55*k,350),fill=col)
            label(d,(x+24+55*k,330-h),fmt(value*100),"mm")
        label(d,(x+55,380),str(j+1),"mm")
    label(d,(20,429),"Группы 1–5 по возрастанию оценки. Светлый столбец — прогноз, тёмный — факт.")
    im.save(OUT/"calibration.png")
    im,d=panel("Средняя оценка персептрона, %")
    for level in range(0,13,2):
        y=350-22*level
        d.line((100,y,858,y),fill="#d8e2e7")
        label(d,(84,y),str(level),"rm")
    curve=pd.read_csv(OUT/"freeze.csv")
    for group,col in [("20–54","#25668b"),("55+","#a34629")]:
        sub=curve[curve.group==group]
        pts=[(100+(v-5)*300,350-2200*p) for v,p in zip(sub.hba1c,sub.score)]
        d.line(pts,fill=col,width=6)
        for x,y in pts:
            d.ellipse((x-5,y-5,x+5,y+5),fill=col)
        label(d,(870,pts[-1][1]),group+" лет")
    for v in sorted(curve.hba1c.unique()):
        label(d,(100+(v-5)*300,385),fmt(v),"mm")
    label(d,(25,445),"Подставленное значение гликированного гемоглобина HbA1c, %")
    im.save(OUT/"freeze.png")
    subgroup=[]
    threshold=float(pd.read_csv(OUT/"metrics.csv").query("block=='full' and model=='MLP'").threshold.iloc[0])
    for name,subset in [("all",test),("complete",test.dropna(subset=BASE+EXAM+LAB)),("female",test[test.RIAGENDR==0]),("male",test[test.RIAGENDR==1])]:
        p=subset.full_MLP.to_numpy()
        y=subset.target.to_numpy()
        flag=p>=threshold
        subgroup.append(dict(group=name,n=len(y),positive=y.sum(),flagged=flag.sum(),detected=y[flag].sum(),**evaluate(y,p)))
    pd.DataFrame(subgroup).to_csv(OUT/"subgroups.csv",index=False)

if __name__=="__main__":
    run()
