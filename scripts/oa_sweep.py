import concurrent.futures as cf, os, time, urllib.parse
import requests
from common import RAW, UA, UNPAYWALL_EMAIL, load_items, append_jsonl, jsonl_index


def get(url, **kw):
    for a in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=40, **kw)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (a + 1))
    return None


def check(it):
    out = dict(item_id=it["item_id"], unpaywall=False, europepmc=False, openalex=False)
    doi = (it.get("doi") or "").replace("https://doi.org/", "").strip()
    if doi:
        u = get(f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}", params={"email": UNPAYWALL_EMAIL})
        if u and u.get("is_oa") and any(l.get("url_for_pdf") or l.get("url_for_landing_page") for l in u.get("oa_locations") or []):
            out["unpaywall"] = True
            out["unpaywall_pdf"] = any(l.get("url_for_pdf") for l in u.get("oa_locations") or [])
        o = get(f"https://api.openalex.org/works/doi:{urllib.parse.quote(doi)}")
        if o:
            locs = [l for l in o.get("locations") or [] if l.get("is_oa") and (l.get("pdf_url") or l.get("landing_page_url"))]
            out["openalex"] = bool(locs); out["openalex_pdf"] = any(l.get("pdf_url") for l in locs)
    pmid = str(it.get("pmid") or "").strip()
    if pmid and pmid.isdigit():
        e = get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={"query": f"EXT_ID:{pmid} AND SRC:MED", "resultType": "core", "format": "json"})
        res = (e or {}).get("resultList", {}).get("result", [])
        if res:
            r0 = res[0]
            out["europepmc"] = r0.get("isOpenAccess") == "Y" or r0.get("inEPMC") == "Y"
    out["any"] = out["unpaywall"] or out["europepmc"] or out["openalex"]
    return out


if __name__ == "__main__":
    items = [it for it in load_items() if it["source"] == "t10" and it["text_level"] != "fulltext"]
    path = os.path.join(RAW, "oa_sweep.jsonl")
    done = set(jsonl_index(path))
    todo = [it for it in items if it["item_id"] not in done]
    print("todo", len(todo), "of", len(items), flush=True)
    with cf.ThreadPoolExecutor(4) as ex:
        for i, rec in enumerate(ex.map(check, todo)):
            append_jsonl(path, rec)
            if i % 200 == 0:
                print(i, rec, flush=True)
