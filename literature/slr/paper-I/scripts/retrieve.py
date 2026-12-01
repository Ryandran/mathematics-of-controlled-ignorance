"""Attempt open-access full-text retrieval for every report sought; writes data/retrieval_log.csv.
PDFs/text are stored OUTSIDE the repository (argument 1) and are not redistributed."""
import csv, json, sys, os, subprocess, urllib.parse, urllib.request, pathlib
HERE=pathlib.Path(__file__).resolve().parent.parent; OUT=pathlib.Path(sys.argv[1])
def oa_locs(rid):
    u="https://api.openalex.org/works/"+rid+"?select=open_access,best_oa_location,locations"
    try: w=json.load(urllib.request.urlopen(u,timeout=60))
    except Exception: return []
    urls=[]
    for loc in ([w.get("best_oa_location")] if w.get("best_oa_location") else [])+(w.get("locations") or []):
        for k in ("pdf_url","landing_page_url"):
            if loc and loc.get(k) and loc.get("is_oa"): urls.append(loc[k])
    if (w.get("open_access") or {}).get("oa_url"): urls.append(w["open_access"]["oa_url"])
    return list(dict.fromkeys(urls))
def fetch(url,dest):
    r=subprocess.run(["curl","-sL","-m","60","-A","Mozilla/5.0","-o",str(dest),"-w","%{http_code} %{content_type}",url],capture_output=True,text=True)
    return r.stdout
rows=[]
for s in json.load(open(HERE/"data/sought.json")):
    rid=s["rid"]; got=""; how=""
    for url in oa_locs(rid):
        if "arxiv.org/abs/" in url: url=url.replace("/abs/","/pdf/")
        st=fetch(url,OUT/f"{rid}.bin")
        if st.startswith("200") and "pdf" in st:
            t=subprocess.run(["pdftotext","-layout",str(OUT/f"{rid}.bin"),str(OUT/f"{rid}.txt")],capture_output=True)
            if (OUT/f"{rid}.txt").exists() and (OUT/f"{rid}.txt").stat().st_size>3000: got="yes"; how=url; break
    rows.append({"sid":s["sid"],"rid":rid,"retrieved":got or "no","source_url":how})
    print(s["sid"],rid,got or "no",how[:70],flush=True)
with open(HERE/"data/retrieval_log.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["sid","rid","retrieved","source_url"]); w.writeheader(); w.writerows(rows)
