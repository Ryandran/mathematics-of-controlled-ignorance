"""Deduplicate raw strand results -> data/records.csv (one row per unique record) + data/dedup_log.json"""
import json, csv, re, pathlib, unicodedata, gzip
HERE=pathlib.Path(__file__).resolve().parent.parent
def abstract(ii):
    if not ii: return ""
    pos=[(p,w) for w,ps in ii.items() for p in ps]; return " ".join(w for _,w in sorted(pos))
def norm(t): t=unicodedata.normalize("NFKD",t or "").lower(); return re.sub(r"[^a-z0-9]+"," ",t).strip()
strands=json.load(open(HERE/"data/strands.json"))
seen={}; order=[]; dup={"by_id":0,"by_doi":0,"by_title_year":0}; total=0
keys_doi={}; keys_ty={}
for s in strands:
    for w in json.load(gzip.open(HERE/f"raw/{s['strand']}.json.gz","rt")):
        total+=1
        wid=w["id"].rsplit("/",1)[-1]; doi=(w.get("doi") or "").lower().replace("https://doi.org/","")
        ty=(norm(w.get("display_name")),w.get("publication_year"))
        if wid in seen: dup["by_id"]+=1; seen[wid]["strands"].add(s["strand"]); continue
        if doi and doi in keys_doi: dup["by_doi"]+=1; seen[keys_doi[doi]]["strands"].add(s["strand"]); continue
        if ty[0] and ty in keys_ty: dup["by_title_year"]+=1; seen[keys_ty[ty]]["strands"].add(s["strand"]); continue
        loc=(w.get("primary_location") or {}); src=(loc.get("source") or {})
        oa=w.get("open_access") or {}
        seen[wid]={"rid":wid,"strands":{s["strand"]},"year":w.get("publication_year"),"type":w.get("type"),
          "language":w.get("language"),"title":w.get("display_name") or "","venue":src.get("display_name") or "",
          "doi":doi,"authors":"; ".join(a["author"]["display_name"] for a in w.get("authorships",[])[:6]),
          "cited_by":w.get("cited_by_count"),"oa_url":oa.get("oa_url") or "","abstract":abstract(w.get("abstract_inverted_index"))}
        order.append(wid)
        if doi: keys_doi[doi]=wid
        if ty[0]: keys_ty[ty]=wid
with open(HERE/"data/records.csv","w",newline="") as f:
    wr=csv.DictWriter(f,fieldnames=["rid","strands","year","type","language","title","venue","doi","authors","cited_by","oa_url","abstract"])
    wr.writeheader()
    for k in order: r=dict(seen[k]); r["strands"]="|".join(sorted(r["strands"])); wr.writerow(r)
log={"identified_total":total,"duplicates_removed":sum(dup.values()),**dup,"unique_records":len(order)}
json.dump(log,open(HERE/"data/dedup_log.json","w"),indent=1); print(log)
