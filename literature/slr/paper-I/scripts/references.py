"""Build an APA-style reference list for included studies (and cited not-retrieved seeds) from OpenAlex metadata."""
import csv, json, urllib.request, pathlib, time
H=pathlib.Path(__file__).resolve().parent.parent; D=H/"data"
s={x["sid"]:x for x in json.load(open(D/"sought.json"))}
inc=[r["sid"] for r in csv.DictReader(open(D/"fulltext_coding.csv")) if r["decision"]=="include"]
extra=["OM01","OM05","OM06","OM07","OM08","OM19","OM22","OM24","OM25"]
def name(a):
    p=a.split(); return (p[-1]+", "+" ".join(x[0]+"." for x in p[:-1])) if len(p)>1 else a
out=[]
for sid in inc+extra:
    w=json.load(urllib.request.urlopen(f"https://api.openalex.org/works/{s[sid]['rid']}?select=authorships,publication_year,display_name,primary_location,doi,type",timeout=60))
    au=[name(a["author"]["display_name"]) for a in w["authorships"]]
    au=", ".join(au[:-1])+(", & " if len(au)>1 else "")+au[-1] if len(au)<=20 else ", ".join(au[:19])+", ... "+au[-1]
    src=((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
    doi=w.get("doi") or ""
    out.append({"sid":sid,"status":"included" if sid in inc else "cited, not retrieved","ref":f"{au} ({w['publication_year']}). {w['display_name']}. {src+'. ' if src else ''}{doi}".strip()})
    time.sleep(0.2)
json.dump(out,open(D/"references.json","w"),indent=1)
for o in sorted(out,key=lambda x:x["ref"]): print(o["sid"],"|",o["ref"])
