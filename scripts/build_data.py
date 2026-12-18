import json, os, random, collections
from common import DATA, RESULTS, T10, read_jsonl


def t10():
    rv = json.load(open(os.path.join(T10, "data", "reviews.json"), encoding="utf-8"))
    crit = json.load(open(os.path.join(T10, "data", "criteria.json"), encoding="utf-8"))
    cal_field = [random.Random(598).choice(sorted(r for r, v in rv.items() if v.get("rung") == g)) for g in (1, 2, 3, 4)]
    idx = {}
    for r in read_jsonl(os.path.join(T10, "data", "text_index.jsonl")):
        idx[r["item_id"]] = r
    rev_out = {r["item_id"]: r for r in read_jsonl(os.path.join(T10, "results", "raw", "reviewer.jsonl")) if "decision" in r}
    items, reviews, flow = [], {}, collections.Counter()
    for it in read_jsonl(os.path.join(T10, "data", "items.jsonl")):
        if it["review_id"] not in crit or it["item_id"] not in idx or idx[it["item_id"]]["text_level"] == "title_only":
            continue
        if it["item_id"] not in rev_out:
            flow["excluded: reviewer output unparseable"] += 1; continue
        role = "calib" if (it["split"] == "calib" or it["review_id"] in cal_field) else "t10dev"
        items.append(dict(item_id=it["item_id"], review_id=it["review_id"], source="t10", role=role, split=it["split"],
                          label=it["label"], text_level=idx[it["item_id"]]["text_level"], title=it.get("title", ""),
                          abstract=it.get("abstract", ""), reason="", doi=(it.get("doi") or "").lower(),
                          pmid=str(it.get("pmid") or "")))
        v = rv[it["review_id"]]
        reviews[it["review_id"]] = dict(review_id=it["review_id"], source="t10", title=v["title"],
                                        criteria=crit[it["review_id"]]["text"],
                                        review_type="Intervention" if v.get("rung", 0) == 0 else "SYNERGY+",
                                        field=v.get("field", "Medicine (Cochrane)"), rung=v.get("rung", 0), role=role)
        flow[role] += 1
    return items, reviews, flow


if __name__ == "__main__":
    I, R, flow = t10()
    with open(os.path.join(DATA, "items.jsonl"), "w", encoding="utf-8") as fo:
        for x in I:
            fo.write(json.dumps(x, ensure_ascii=False) + "\n")
    json.dump(R, open(os.path.join(DATA, "reviews.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    out = dict(t10=dict(flow), reviews_by_role={k: len({x["review_id"] for x in I if x["role"] == k}) for k in ("calib", "t10dev")})
    json.dump(out, open(os.path.join(RESULTS, "flow.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
