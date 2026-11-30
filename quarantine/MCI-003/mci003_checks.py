# Exploratory checks on MCI-003 (executed by auditor). Uses the notebook's own
# dictionary A and greedy routine `run`, loaded from the notebook.
import json, sys, numpy as np, pandas as pd
nb=json.load(open(sys.argv[1],encoding='utf-8'))
code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
g={}
exec(code[0].replace('from IPython.display import display',''),g)   # x, A
exec(code[1].split('rows=[]')[0],g)                                   # run()
A,x,run=g['A'],g['x'],g['run']; n,p=A.shape
rng=np.random.default_rng(2026)
rows=[]; same=0; total=0
for noise in [.2,1.,3.]:
  for t in range(200):
    truth=rng.choice(p,3,replace=False); beta=rng.choice([-1,1],3)*np.array([1.,.6,.3])
    clean=A[:,truth]@beta; y=clean+rng.normal(0,noise,n)
    # (1) full greedy, 8 additions (notebook routine)
    hist=run(y,truth,'full',rng); pred_g=hist[-1][3]
    b=A.T@y/n
    # (2) single projection pass, keep 8 largest |b| (32 evaluations)
    top8=np.argsort(-np.abs(b))[:8]
    sel_g=set()
    r=y.copy()
    for _ in range(8):
        pr=A.T@r/n; j=int(np.argmax(np.where(np.isin(np.arange(p),list(sel_g)),-1,np.abs(pr)))); sel_g.add(j); r-=A[:,j]*pr[j]
    same+=sel_g==set(top8.tolist()); total+=1
    # (3) universal hard threshold with sigma estimated from data (MAD of coefficients)
    s_hat=np.median(np.abs(b))/0.6745*np.sqrt(n)
    tau=s_hat*np.sqrt(2*np.log(p)/n); keep=np.flatnonzero(np.abs(b)>tau)
    pred_t=A[:,keep]@b[keep]
    for name,sel,pred in [('greedy 8 (notebook)',top8,pred_g),('threshold (data-driven)',keep,pred_t)]:
        sel=set(np.asarray(sel).tolist()); hits=len(sel&set(truth.tolist()))
        rows.append((noise,name,hits==3,hits,len(sel)-hits,np.mean((pred-clean)**2)))
print(f'Greedy selection set equals single-pass top-8 in {same}/{total} trials')
r=pd.DataFrame(rows,columns=['noise','method','recovered','hits','false_pos','clean_mse'])
pd.set_option('display.width',200)
print(r.groupby(['noise','method']).agg(recovery=('recovered','mean'),hits=('hits','mean'),false_pos=('false_pos','mean'),clean_mse=('clean_mse','mean')).round(4).to_string())
