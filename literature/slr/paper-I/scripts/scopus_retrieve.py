"""Resolve Scopus-only included records in OpenAlex (by DOI) and attempt OA full-text retrieval (same rules as retrieve.py/retrieve2.py)."""
import csv, json, sys, re, subprocess, urllib.request, urllib.parse, pathlib, difflib, time
H=pathlib.Path(__file__).resolve().parent.parent; D=H/"data"; OUT=pathlib.Path(sys.argv[1])
def fetch(url,dest):
    return subprocess.run(["curl","-sL","-m","60","-A","Mozilla/5.0","-o",str(dest),"-w","%{http_code} %{content_type}",url],capture_output=True,text=True).stdout
def ok(rid):
    subprocess.run(["pdftotext","-layout",str(OUT/f"{rid}.bin"),str(OUT/f"{rid}.txt")],capture_output=True)
    p=OUT/f"{rid}.txt"; return p.exists() and p.stat().st_size>3000
out=[]
for r in csv.DictReader(open(D/"scopus_screening_log.csv")):
    if r["ta_decision"]!="INC": continue
    rid="SCOPUS-"+r["sno"]; urls=[]
    try:
        w=json.load(urllib.request.urlopen("https://api.openalex.org/works/doi:"+r["doi"],timeout=60)); rid=w["id"].rsplit("/",1)[-1]
        for l in w.get("locations") or []:
            if l.get("is_oa"):
                urls+=[u for u in (l.get("pdf_url"),l.get("landing_page_url")) if u]
                lp=l.get("landing_page_url") or ""
                if "hal." in lp: urls.append(lp.rstrip("/")+"/document")
    except Exception: pass
    q=urllib.parse.quote('ti:"'+re.sub(r'[^A-Za-z0-9 ]',' ',r["title"])[:120]+'"')
    try:
        x=urllib.request.urlopen(f"https://export.arxiv.org/api/query?search_query={q}&max_results=3",timeout=60).read().decode()
        for ent in re.findall(r"<entry>(.*?)</entry>",x,re.S):
            t=re.sub(r"\s+"," ",re.search(r"<title>(.*?)</title>",ent,re.S).group(1)); i=re.search(r"<id>http://arxiv.org/abs/(.*?)</id>",ent).group(1)
            if difflib.SequenceMatcher(None,t.lower(),r["title"].lower()).ratio()>0.85: urls.append("https://arxiv.org/pdf/"+i)
        time.sleep(3)
    except Exception: pass
    got="no"; how=""
    for u in dict.fromkeys(urls):
        if "arxiv.org/abs/" in u: u=u.replace("/abs/","/pdf/")
        st=fetch(u,OUT/f"{rid}.bin")
        if st.startswith("200") and ok(rid): got="yes"; how=u; break
    out.append({"sid":r["sno"],"rid":rid,"doi":r["doi"],"title":r["title"],"year":r["year"],"retrieved":got,"source_url":how}); print(r["sno"],rid,got,how[:60],flush=True)
with open(D/"scopus_retrieval_log.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
