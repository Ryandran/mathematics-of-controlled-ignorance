# Exploratory checks on MCI-002 (executed by auditor). Reuses the notebook's
# coding scheme verbatim (BASIS, gamma_len, compare) loaded from the notebook.
import json, sys, numpy as np, pandas as pd
nb=json.load(open(sys.argv[1],encoding='utf-8'))
code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
g={'display':lambda *a:None}
exec(code[0].replace('from IPython.display import display',''),g)  # imports, seed
exec(code[1].split("x=rng.uniform")[0],g)                             # Q, BASIS, gamma_len, compare
compare,BASIS,Q=g['compare'],g['BASIS'],g['Q']
rng=np.random.default_rng(2026)
xt=np.linspace(-3,3,301)
def bic_select(x,y):
    n=len(x); best=None
    for name,fn in BASIS.items():
        A=fn(x); b=np.linalg.lstsq(A,y,rcond=None)[0]; rss=np.sum((A@b-y)**2)
        v=n*np.log(max(rss/n,1e-300))+A.shape[1]*np.log(n)
        if best is None or v<best[0]: best=(v,name)
    return best[1]
on_grid ={'constant':lambda x:np.full_like(x,1.),'linear':lambda x:1+2*x,'quadratic':lambda x:1+2*x+x*x,'sine':lambda x:1+2*np.sin(x)}
off_grid={'constant':lambda x:np.full_like(x,1.07),'linear':lambda x:1.07+1.93*x,'quadratic':lambda x:1.07+1.93*x+0.96*x*x,'sine':lambda x:1.07+1.93*np.sin(x)}
rows=[]
for label,funcs in [('on-grid coefficients (as in MCI-002)',on_grid),('off-grid coefficients',off_grid)]:
  for noise in [.125,.5]:
    for name,f in funcs.items():
      for t in range(100):
        x=rng.uniform(-1,1,80); y=f(x)+rng.normal(0,noise,len(x))
        d=compare(x,y,xt,f(xt)); w=d.loc[d.J_full.idxmin()]
        rows.append((label,noise,'J_full (MDL)',w.Representation==name,w.Test_RMSE))
        rows.append((label,noise,'BIC',bic_select(x,np.rint(y/Q)*Q)==name,np.nan))
r=pd.DataFrame(rows,columns=['setting','noise','criterion','correct','rmse'])
out=r.groupby(['setting','noise','criterion']).agg(recovery_pct=('correct',lambda s:100*s.mean()),median_test_rmse=('rmse','median'))
pd.set_option('display.width',200); print(out.round(4))
