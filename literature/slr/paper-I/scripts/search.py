"""SLR-P1 search: runs every strand in data/strands.json against OpenAlex and stores raw results.
Usage: python scripts/search.py   (optional env OPENALEX_MAILTO for the polite pool)"""
import json, os, gzip, time, datetime, urllib.parse, urllib.request, pathlib
HERE=pathlib.Path(__file__).resolve().parent.parent
BASE="https://api.openalex.org/works"
def get(params):
    params=dict(params)
    if os.environ.get("OPENALEX_MAILTO"): params["mailto"]=os.environ["OPENALEX_MAILTO"]
    url=BASE+"?"+urllib.parse.urlencode(params, safe=":,|()\"*")
    for k in range(6):
        try:
            with urllib.request.urlopen(url, timeout=90) as r: return json.load(r), url
        except Exception as e:
            err=e; time.sleep(3*(k+1))
    raise err
import sys
only=set(sys.argv[1:])  # optional: run only these strand IDs and append to the log
log=json.load(open(HERE/"data/search_log.json")) if only and (HERE/"data/search_log.json").exists() else []
for s in json.load(open(HERE/"data/strands.json")):
    if only and s["strand"] not in only: continue
    recs=[]; cursor="*"; first=None
    while cursor:
        d,u=get({"filter":"title_and_abstract.search:"+s["query"],"per-page":200,"cursor":cursor})
        first=first or u.replace("cursor=%2A","cursor=*")
        recs+=d["results"]; cursor=d["meta"].get("next_cursor")
        if not d["results"]: break
    json.dump(recs,gzip.open(HERE/f"raw/{s['strand']}.json.gz","wt"))
    log.append({"strand":s["strand"],"query":s["query"],"date":datetime.date.today().isoformat(),
                "request_url_first_page":first,"n_reported":d["meta"]["count"],"n_downloaded":len(recs)})
    print(s["strand"],d["meta"]["count"],len(recs))
json.dump(log,open(HERE/"data/search_log.json","w"),indent=1)
