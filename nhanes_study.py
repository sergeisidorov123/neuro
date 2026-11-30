"""Временная валидация моделей, проверка блоков признаков и замораживание."""
import numpy as np
import pandas as pd
from nhanes_data import BASE, EXAM, LAB, ROOT, OUT
from models import sigmoid

def evaluate(y,p):
    group = pd.DataFrame({"y":y,"p":p}).groupby("p",sort=True).y.agg(["sum","count"]).iloc[::-1]
    tp=group["sum"].cumsum()
    fp=(group["count"]-group["sum"]).cumsum()
    recall=tp/y.sum()
    auc=np.trapezoid(np.r_[0,recall],np.r_[0,fp/(len(y)-y.sum())])
    ap=np.sum(np.diff(np.r_[0,recall])*tp/(tp+fp))
    return dict(auc=auc,ap=ap,brier=np.mean((p-y)**2))

def train(kind,x,y,v,z):
    rng=np.random.default_rng(42)
    centers=x[rng.choice(len(x),32,replace=False)]
    w=rng.normal(0,.15,(x.shape[1],16))
    b=np.zeros(16)
    def hidden(a):
        if kind=="RBF":
            return np.exp(-np.sum((a[:,None]-centers)**2,axis=2)/(2*x.shape[1]))
        if kind=="MLP":
            return np.tanh(a@w+b)
        return a
    cached=hidden(x) if kind!="MLP" else None
    hsize=hidden(x[:1]).shape[1]
    out=rng.normal(0,.05,hsize)
    offset=np.log(y.mean()/(1-y.mean()))
    best=np.inf
    for epoch in range(1,121):
        for batch in np.array_split(rng.permutation(len(x)),43):
            h=hidden(x[batch]) if cached is None else cached[batch]
            err=(sigmoid(h@out+offset)-y[batch])/len(batch)
            if kind=="MLP":
                delta=err[:,None]*out*(1-h*h)
                w-=.2*(x[batch].T@delta + .0002*w)
                b-=.2*delta.sum(0)
            out-=.2*(h.T@err+.0002*out)
            offset-=.2*err.sum()
        p=sigmoid(hidden(v)@out+offset)
        loss=-np.mean(z*np.log(p)+(1-z)*np.log1p(-p))
        if loss<best:
            best=loss
            state=(w.copy(),b.copy(),out.copy(),offset,epoch)
    w,b,out,offset,epoch=state
    return lambda a:sigmoid(hidden(a)@out+offset),epoch,best

def run():
    data=pd.read_csv(ROOT/"data/nhanes_analysis.csv")
    train_ids=data.cycle<2015
    valid=data.cycle==2015
    test=data.cycle==2017
    y=data.target.to_numpy()
    scores=[]
    saved={}
    for block,cols in [("base",BASE),("exam",BASE+EXAM),("full",BASE+EXAM+LAB)]:
        raw=data[cols]
        clean=raw.fillna(raw[train_ids].median())
        mean,sd=clean[train_ids].mean(),clean[train_ids].std()
        x=((clean-mean)/sd).clip(-5,5).to_numpy()
        for kind in ("LR","MLP","RBF"):
            predict,epoch,loss=train(kind,x[train_ids],y[train_ids],x[valid],y[valid])
            pv=predict(x[valid])
            p=predict(x[test])
            threshold=np.quantile(pv,.9)
            selected=p>=threshold
            scores.append(dict(block=block,model=kind,features=len(cols),epoch=epoch,val_loss=loss,
                               **evaluate(y[test],p),threshold=threshold, flagged=selected.sum(),
                               detected=y[test][selected].sum()))
            saved[block,kind]=p
            if block=="full" and kind=="MLP":
                # Перемешиваем целый блок одной перестановкой: взаимосвязи
                # внутри блока сохраняются, связь с остальной записью исчезает.
                rng=np.random.default_rng(108)
                groups={"Демография": BASE, "Анкета": EXAM[:3],
                        "Антропометрия": EXAM[3:6], "Давление и пульс": EXAM[6:],
                        "Липиды и HbA1c": LAB[:3], "Общий анализ крови": LAB[3:]}
                importance=[]
                reference=evaluate(y[test],p)["auc"]
                for label,fields in groups.items():
                    indices=[cols.index(field) for field in fields]
                    drops=[]
                    for repeat in range(20):
                        perturbed=x[test].copy()
                        perturbed[:,indices]=perturbed[rng.permutation(len(perturbed))][:,indices]
                        drops.append(reference-evaluate(y[test],predict(perturbed))["auc"])
                    importance.append(dict(block=label,mean=np.mean(drops),minimum=min(drops),maximum=max(drops)))
                pd.DataFrame(importance).to_csv(OUT/"permutation.csv",index=False)
                curves=[]
                for name,group in [("20–54",data.RIDAGEYR<55),("55+",data.RIDAGEYR>=55)]:
                    subset=x[test & group].copy()
                    for value in [5,5.5,6,6.5,7,7.5]:
                        subset[:,cols.index("LBXGH")]=(value-mean.LBXGH)/sd.LBXGH
                        curves.append(dict(group=name,hba1c=value,score=predict(subset).mean(),n=len(subset)))
                pd.DataFrame(curves).to_csv(OUT/"freeze.csv",index=False)
    pd.DataFrame(scores).to_csv(OUT/"metrics.csv",index=False)
    pred=data.loc[test,["SEQN","target"]].copy()
    for (block,kind),p in saved.items():
        pred[f"{block}_{kind}"]=p
    pred.to_csv(OUT/"predictions.csv",index=False)
    # Парное сравнение с повторной выборкой внутри каждого класса.
    rng=np.random.default_rng(2026)
    labels=y[test]
    def pairs(p):
        d=p[labels==1,None]-p[labels==0]
        return (d>0)+.5*(d==0)
    intervals=[]
    for a,b in [("exam","base"),("full","exam")]:
        change=pairs(saved[a,"MLP"])-pairs(saved[b,"MLP"])
        n,m=change.shape
        # Мультиномиальные веса сохраняют парность без копирования матриц.
        positive=rng.multinomial(n,np.full(n,1/n),size=1000)/n
        negative=rng.multinomial(m,np.full(m,1/m),size=1000)/m
        draws=np.sum((positive@change)*negative,axis=1)
        intervals.append(dict(comparison=f"{a}-{b}",delta=change.mean(),low=np.quantile(draws,.025),high=np.quantile(draws,.975)))
    pd.DataFrame(intervals).to_csv(OUT/"intervals.csv",index=False)
    stats=[]
    for col in BASE+EXAM+LAB:
        s=data[col]
        stats.append(dict(feature=col,missing=s.isna().sum(),median0=s[y==0].median(),median1=s[y==1].median(),p01=s.quantile(.01),p99=s.quantile(.99)))
    pd.DataFrame(stats).to_csv(OUT/"eda.csv",index=False)

if __name__=="__main__":
    run()
