"""Compute PRISMA 2020 counts from the logs, check invariants I1-I8, draw the flow diagram and the K x report matrix."""
import csv, json, collections, pathlib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H=pathlib.Path(__file__).resolve().parent.parent; D=H/"data"
log=json.load(open(D/"search_log.json")); dd=json.load(open(D/"dedup_log.json"))
dec={}
for fn in sorted(D.glob("ta_decisions_0*.txt")):
    for l in open(fn):
        n,c,w=l.rstrip("\n").split(":",2); dec[int(n)]=c
sought=json.load(open(D/"sought.json")); ret={r["sid"]:r["retrieved"] for r in csv.DictReader(open(D/"retrieval_log.csv"))}
# Scopus (second database, run by the researcher on 2 Dec 2026)
SC=(D/"scopus_dedup_log.json").exists()
if SC:
    sdd=json.load(open(D/"scopus_dedup_log.json"))
    sdec={r["sno"]:r["ta_decision"] for r in csv.DictReader(open(D/"scopus_screening_log.csv"))}
    for r in csv.DictReader(open(D/"scopus_retrieval_log.csv")):
        ret[r["sid"]]=r["retrieved"]; sought.append({"sid":r["sid"],"rid":r["rid"],"title":r["title"],"year":r["year"],"source":"database"})
cod={r["sid"]:r for r in csv.DictReader(open(D/"fulltext_coding.csv"))}
db=[s for s in sought if s["source"]=="database"]; om=[s for s in sought if s["source"]!="database"]
def ft(group):
    a=[s for s in group if ret[s["sid"]]=="yes"]
    exc=collections.Counter(cod[s["sid"]]["f_code"] for s in a if cod[s["sid"]]["decision"]=="exclude")
    add=sum(1 for s in a if cod[s["sid"]]["decision"]=="additional report")
    inc=sum(1 for s in a if cod[s["sid"]]["decision"]=="include")
    return {"sought":len(group),"not_retrieved":len(group)-len(a),"assessed":len(a),"excluded":dict(exc),"additional_reports":add,"studies_included":inc}
allta=list(dec.values())+(list(sdec.values()) if SC else [])
c={"identified_openalex":sum(x["n_downloaded"] for x in log),"identified_scopus":sdd["identified_total"] if SC else 0,
   "duplicates_removed":dd["duplicates_removed"]+((sdd["duplicates_within_scopus"]+sum(sdd["duplicates_of_openalex"].values())) if SC else 0),
   "screened":len(allta),"ta_excluded":dict(sorted(collections.Counter(v for v in allta if v!="INC").items())),
   "db":ft(db),"other_methods":{"identified":len(om),**ft(om)}}
c["identified_database"]=c["identified_openalex"]+c["identified_scopus"]
c["studies_included_total"]=c["db"]["studies_included"]+c["other_methods"]["studies_included"]
c["reports_of_included_total"]=c["studies_included_total"]+c["db"]["additional_reports"]+c["other_methods"]["additional_reports"]
# invariants
inv={}
inv["I1 identified - removed = screened"]=c["identified_database"]-c["duplicates_removed"]==c["screened"]
ta_exc=sum(c["ta_excluded"].values())
inv["I2 screened - excluded(T/A) = sought (database)"]=c["screened"]-ta_exc==c["db"]["sought"]
inv["I3 sum of E codes = excluded(T/A)"]=sum(v for k,v in c["ta_excluded"].items() if k.startswith("E"))==ta_exc
for g in ("db","other_methods"):
    x=c[g]
    inv[f"I4[{g}] sought - not retrieved = assessed"]=x["sought"]-x["not_retrieved"]==x["assessed"]
    inv[f"I5[{g}] assessed - F1/F3 - F2 = studies"]=x["assessed"]-sum(x["excluded"].values())-x["additional_reports"]==x["studies_included"]
    inv[f"I6[{g}] excluded reports carry only F codes"]=all(k.startswith("F") for k in x["excluded"])
inv["I7 coded included rows = studies included"]=sum(1 for r in cod.values() if r["decision"]=="include")==c["studies_included_total"]
inv["I8 no 'registers' box used (no study registers searched)"]=True
c["invariants"]={k:bool(v) for k,v in inv.items()}
json.dump(c,open(D/"prisma_counts.json","w"),indent=1)
for k,v in inv.items(): print(("PASS " if v else "FAIL ")+k)
print(json.dumps({k:v for k,v in c.items() if k!="invariants"},indent=1))
# ---- flow diagram
fig,ax=plt.subplots(figsize=(11,9)); ax.axis("off"); ax.set_xlim(0,11); ax.set_ylim(0,10)
def box(x,y,w,h,t,fc="#ffffff"):
    ax.add_patch(plt.Rectangle((x,y),w,h,fc=fc,ec="#333",lw=1)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=8.2,wrap=True)
def arr(x1,y1,x2,y2): ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="->",color="#333"))
ex=c["ta_excluded"]; d=c["db"]; o=c["other_methods"]
ax.text(2.6,9.75,"Identification of studies via databases",ha="center",fontsize=10,weight="bold")
ax.text(8.9,9.75,"Identification via other methods",ha="center",fontsize=10,weight="bold")
box(0.2,8.3,4.6,1.2,f"Records identified from databases: n = {c['identified_database']}\nOpenAlex (S01–S13) n = {c['identified_openalex']}\nScopus (S01–S13) n = {c['identified_scopus']}\nRegisters: not searched")
box(5.4,8.3,2.0,1.2,f"Removed before screening:\nduplicates n = {c['duplicates_removed']}\n(within databases and\nScopus ∩ OpenAlex)")
box(7.9,8.3,2.9,1.2,f"Records identified from:\nknown-item seeds n = {sum(1 for s in om if 'seed' in s.get('route',''))}\nweb search / citation\nchasing n = {sum(1 for s in om if 'web' in s.get('route',''))}")
box(0.2,6.6,4.6,1.0,f"Records screened (title/abstract)\nn = {c['screened']}")
box(5.4,6.2,2.0,1.8,"Records excluded\nn = %d\n"%ta_exc+"\n".join(f"{k}: {v}" for k,v in ex.items()),fc="#f6f6f6")
box(0.2,4.9,4.6,1.0,f"Reports sought for retrieval\nn = {d['sought']}")
box(5.4,4.9,2.0,1.0,f"Reports not retrieved\nn = {d['not_retrieved']}")
box(7.9,4.9,2.9,1.0,f"Reports sought: n = {o['sought']}\nNot retrieved: n = {o['not_retrieved']}")
box(0.2,3.0,4.6,1.2,f"Reports assessed for eligibility\nn = {d['assessed']}")
fx=lambda e: "\n".join(f"{k}: {v}" for k,v in e.items()) or "none"
box(5.4,2.7,2.0,1.8,f"Reports excluded:\n{fx(d['excluded'])}\nAdditional reports of\nincluded studies (F2): {d['additional_reports']}",fc="#f6f6f6")
box(7.9,2.7,2.9,1.8,f"Reports assessed: n = {o['assessed']}\nExcluded: {fx(o['excluded'])}\nAdditional reports (F2): {o['additional_reports']}",fc="#f6f6f6")
box(0.2,0.6,10.6,1.3,f"Studies included in review: n = {c['studies_included_total']}  (database {d['studies_included']}, other methods {o['studies_included']})\nReports of included studies: n = {c['reports_of_included_total']}",fc="#eef4ff")
arr(2.5,8.3,2.5,7.6); arr(4.8,8.9,5.4,8.9); arr(2.5,6.6,2.5,5.9); arr(4.8,7.1,5.4,7.1); arr(2.5,4.9,2.5,4.2); arr(4.8,5.4,5.4,5.4)
arr(2.5,3.0,2.5,1.9); arr(4.8,3.6,5.4,3.6); arr(9.35,8.3,9.35,5.9); arr(9.35,4.9,9.35,4.5); arr(9.35,2.7,9.35,1.9)
ax.text(0.2,0.15,"Codes: E1 off-topic/homonym · E2 application of a standard method · E3 not English · E4 not scholarly · E5 certificate in another sense · E6 theory not bearing on K1–K8 (amendment A1) · F1 no mapping to K1–K8 · F2 superseded version",fontsize=6.8)
fig.savefig(H/"figures/prisma_flow.png",dpi=200,bbox_inches="tight"); fig.savefig(H/"figures/prisma_flow.svg",bbox_inches="tight")
# ---- K x report matrix
Ks=[f"K{i}" for i in range(1,9)]; rows=[r for r in cod.values() if r["decision"]=="include"]
val={"PE":3,"PP":2,"PA":1,"":0}
M=[[val[r[k]] for k in Ks] for r in rows]
fig,ax=plt.subplots(figsize=(6.5,12)); cm=matplotlib.colors.ListedColormap(["#ffffff","#d9e6f2","#7fa7cf","#1f4e79"])
ax.imshow(M,cmap=cm,vmin=0,vmax=3,aspect="auto")
ax.set_xticks(range(8),Ks); ax.set_yticks(range(len(rows)),[r["sid"]+" "+r["community"][:28] for r in rows],fontsize=6.5)
for i,r in enumerate(rows):
    for j,k in enumerate(Ks):
        if r[k]: ax.text(j,i,r[k],ha="center",va="center",fontsize=6,color="white" if val[r[k]]==3 else "black")
ax.set_title("Prior-art coding: PE exact · PP partial · PA adjacent",fontsize=9)
fig.savefig(H/"figures/k_matrix.png",dpi=200,bbox_inches="tight")
