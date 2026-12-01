"""Second retrieval pass for reports not retrieved: HAL /document, Zenodo files API, arXiv title match."""
import csv, json, re, sys, subprocess, urllib.parse, urllib.request, pathlib, difflib, time
HERE=pathlib.Path(__file__).resolve().parent.parent; OUT=pathlib.Path(sys.argv[1])
sought={s["sid"]:s for s in json.load(open(HERE/"data/sought.json"))}
log=list(csv.DictReader(open(HERE/"data/retrieval_log.csv")))
def fetch(url,dest):
    r=subprocess.run(["curl","-sL","-m","60","-A","Mozilla/5.0","-o",str(dest),"-w","%{http_code} %{content_type}",url],capture_output=True,text=True); return r.stdout
def totext(rid):
    subprocess.run(["pdftotext","-layout",str(OUT/f"{rid}.bin"),str(OUT/f"{rid}.txt")],capture_output=True)
    p=OUT/f"{rid}.txt"; return p.exists() and p.stat().st_size>3000
def candidates(rid,title):
    urls=[]
    try:
        w=json.load(urllib.request.urlopen(f"https://api.openalex.org/works/{rid}?select=locations,doi",timeout=60))
        for l in w.get("locations") or []:
            u=l.get("landing_page_url") or ""
            if "hal." in u or "hal-" in u: urls.append(u.rstrip("/")+"/document")
            m=re.search(r"zenodo\.(\d+)",u+(w.get("doi") or ""))
            if m:
                try:
                    z=json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{m.group(1)}",timeout=60))
                    urls+= [f["links"]["self"] for f in z.get("files",[]) if f["key"].lower().endswith(".pdf")]
                except Exception: pass
    except Exception: pass
    q=urllib.parse.quote('ti:"'+re.sub(r'[^A-Za-z0-9 ]',' ',title)[:120]+'"')
    try:
        x=urllib.request.urlopen(f"https://export.arxiv.org/api/query?search_query={q}&max_results=3",timeout=60).read().decode()
        for ent in re.findall(r"<entry>(.*?)</entry>",x,re.S):
            t=re.sub(r"\s+"," ",re.search(r"<title>(.*?)</title>",ent,re.S).group(1)); i=re.search(r"<id>http://arxiv.org/abs/(.*?)</id>",ent).group(1)
            if difflib.SequenceMatcher(None,t.lower(),title.lower()).ratio()>0.9: urls.append("https://arxiv.org/pdf/"+i)
        time.sleep(3)
    except Exception: pass
    return urls
for row in log:
    if row["retrieved"]=="yes": continue
    s=sought[row["sid"]]
    for u in candidates(row["rid"],s["title"]):
        st=fetch(u,OUT/f"{row['rid']}.bin")
        if st.startswith("200") and totext(row["rid"]): row["retrieved"]="yes"; row["source_url"]=u; break
    print(row["sid"],row["retrieved"],row["source_url"][:60],flush=True)
with open(HERE/"data/retrieval_log.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["sid","rid","retrieved","source_url"]); w.writeheader(); w.writerows(log)
