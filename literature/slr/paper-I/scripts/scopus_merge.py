"""Merge Scopus exports (raw/scopus/scopus_Sxx.csv, run 2 Dec 2026 by the researcher) with the OpenAlex record set.
Writes data/scopus_records.csv (unique Scopus records not already in OpenAlex) and data/scopus_dedup_log.json."""
import csv, json, re, unicodedata, pathlib, collections
H=pathlib.Path(__file__).resolve().parent.parent; D=H/"data"
def norm(t): t=unicodedata.normalize("NFKD",t or "").lower(); return re.sub(r"[^a-z0-9]+"," ",t).strip()
oa=list(csv.DictReader(open(D/"records.csv")))
oa_doi={r["doi"].lower() for r in oa if r["doi"]}; oa_ty={(norm(r["title"]),str(r["year"])) for r in oa}; oa_t={norm(r["title"]) for r in oa}
per={}; seen={}; within=0; total=0; overlap=collections.Counter()
for f in sorted((H/"raw/scopus").glob("scopus_S*.csv")):
    s=f.stem.split("_")[1]; rows=list(csv.DictReader(open(f,encoding="utf-8-sig"))); per[s]=len(rows); total+=len(rows)
    for x in rows:
        eid=x["EID"]; doi=(x.get("DOI") or "").lower()
        if eid in seen: within+=1; seen[eid]["strands"].add(s); continue
        rec={"eid":eid,"strands":{s},"year":x["Year"],"title":x["Title"],"doi":doi,"authors":x["Authors"],"venue":x["Source title"],"type":x["Document Type"],"language":x["Language of Original Document"],"abstract":x["Abstract"]}
        if doi and doi in oa_doi: rec["in_openalex"]="doi"
        elif (norm(x["Title"]),x["Year"]) in oa_ty: rec["in_openalex"]="title+year"
        elif norm(x["Title"]) in oa_t: rec["in_openalex"]="title"
        else: rec["in_openalex"]=""
        seen[eid]=rec
recs=list(seen.values())
new=[r for r in recs if not r["in_openalex"]]
with open(D/"scopus_records.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=["sno","eid","strands","year","title","doi","authors","venue","type","language","in_openalex","abstract"]); w.writeheader()
    for i,r in enumerate(recs,1): r=dict(r); r["strands"]="|".join(sorted(r["strands"])); w.writerow({"sno":f"SC{i:03d}",**r})
log={"search_date":"2026-12-02","run_by":"researcher (R2), Scopus Advanced search, TITLE-ABS-KEY, no filters","per_strand_exported":per,
     "identified_total":total,"duplicates_within_scopus":within,"unique_scopus":len(recs),
     "duplicates_of_openalex":dict(collections.Counter(r["in_openalex"] for r in recs if r["in_openalex"])),"new_unique":len(new)}
json.dump(log,open(D/"scopus_dedup_log.json","w"),indent=1); print(json.dumps(log,indent=1))
