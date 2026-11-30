# Exploratory check (not part of MCI-001): does the UDP product beat standard
# training-data-only model selection? Same synthetic setup as MCI-001.
import numpy as np, pandas as pd
P_=np.polynomial.polynomial
rng=np.random.default_rng(1)
truth=lambda x:2*x+x*x
xi=np.linspace(-1,1,201); xo=np.r_[np.linspace(-3,-1.01,200),np.linspace(1.01,3,200)]
DEG=[0,1,2,3,5,9]
def select(x,y):
    n=len(x); s=max(np.std(y),1e-12); out={}
    rows=[]
    for d in DEG:
        c=P_.polyfit(x,y,d); k=d+1
        rss=np.sum((P_.polyval(x,c)-y)**2)
        ri=np.sqrt(np.mean((P_.polyval(xi,c)-truth(xi))**2))   # oracle (clean truth)
        ro=np.sqrt(np.mean((P_.polyval(xo,c)-truth(xo))**2))   # oracle (clean truth OOD)
        rtr=np.sqrt(rss/n)                                      # training only
        # 5-fold CV RMSE, training only
        idx=np.arange(n); folds=np.array_split(idx,5); cv=[]
        for f in folds:
            m=np.ones(n,bool); m[f]=False
            cc=P_.polyfit(x[m],y[m],d); cv.append(np.mean((P_.polyval(x[f],cc)-y[f])**2))
        rows.append(dict(d=d,k=k,
            UDP_oracle=(1/(1+k))*(1/(1+ri/s))*(1/(1+ro/s)),
            UDP_train_only=(1/(1+k))*(1/(1+rtr/s)),
            neg_BIC=-(n*np.log(max(rss/n,1e-300))+k*np.log(n)),
            neg_AIC=-(n*np.log(max(rss/n,1e-300))+2*k),
            neg_CV=-np.mean(cv)))
    df=pd.DataFrame(rows)
    return {m:int(df.loc[df[m].idxmax(),'d']) for m in df.columns if m not in('d','k')}
res=[]
for noise in [0.1,.5,1.,2.]:
    for t in range(200):
        x=rng.uniform(-1,1,100); y=truth(x)+rng.normal(0,noise,100)
        for m,d in select(x,y).items(): res.append((noise,m,d==2))
out=pd.DataFrame(res,columns=['noise','method','correct']).groupby(['noise','method']).correct.mean().unstack()*100
print(out.round(1))
