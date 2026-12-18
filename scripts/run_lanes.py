import concurrent.futures as cf, json, os, re, sys
from common import DATA, RAW, T10, load_items, load_json, append_jsonl, jsonl_index, text, jev_call
import compile_forms as cfm

R = load_json("reviews.json")
T10RAW = os.path.join(T10, "results", "raw")
_forms = {}


def form(rid, v="compiled"):
    if (rid, v) not in _forms:
        _forms[(rid, v)] = cfm.form(rid, v)
    return _forms[(rid, v)]


# ------------------------------------------------------------------ quote location (as T10)
def norm(s):
    s = s.lower().replace("’", "'").replace("–", "-").replace("—", "-").replace("‐", "-")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def locate(quote, pn):
    q = norm(quote)
    if len(q) < 12:
        return False
    if q in pn:
        return True
    w = q.split()
    if len(w) < 8:
        return False
    grams = [" ".join(w[i:i + 5]) for i in range(len(w) - 4)]
    return sum(g in pn for g in grams) / len(grams) >= 0.8


def located_quotes(rev, paper, skip=None):
    pn = norm(paper); out, seen = [], set()
    for i, c in enumerate(rev.get("criteria", [])):
        if i == skip:
            continue
        for q in c.get("quotes", []) or []:
            if isinstance(q, str) and locate(q, pn) and norm(q) not in seen:
                seen.add(norm(q)); k = pn.find(norm(q)[:40]); out.append((k if k >= 0 else 10 ** 9, q.strip()))
    return [q for _, q in sorted(out)]


def rationale_sentences(rev, skip=None):
    """Only the reviewer's reasoning sentences: no judgment labels, no decision field, no criterion names."""
    s = [c.get("rationale", "").strip() for i, c in enumerate(rev.get("criteria", [])) if i != skip]
    if skip is None:
        s.append((rev.get("rationale") or "").strip())
    return [x for x in s if x]


def numbered(lines, tag):
    return "\n".join(f"{tag} {i + 1}: {q}" for i, q in enumerate(lines))


# ------------------------------------------------------------------ Jev lanes
def t10_questions(f):
    qs = {c["id"]: {"type": "choice", "instructions": c["instructions"],
                    "criteria": {"met": c["met"], "not_met": c["not_met"], "not_reported": c["not_reported"]}}
          for c in f["criteria"]}
    qs["final"] = {"type": "choice", "instructions": f["final"]["instructions"],
                   "criteria": {"include": f["final"]["include"], "exclude": f["final"]["exclude"]}}
    return qs


def jev_lhol(it, REV=None):
    return jev_call(it["item_id"], {"candidate_study": text(it, "B")}, t10_questions(form(it["review_id"], "lunahol")), "jev_lhol")


def jev_hol_r(it, REV, skip=None, stage="jev_hol_r"):
    """P_R on the holistic form: Jev reads ONLY the reviewer's rationale sentences (no judgments, no decision field)."""
    s = rationale_sentences(REV[it["item_id"]], skip)
    if not s:
        return dict(item_id=it["item_id"], empty=True)
    return jev_call(it["item_id"], {"stated_reasoning": numbered(s, "Statement")}, t10_questions(hol_form(it)), stage)


def hol_form(it):
    """T10's own holistic form for the item's review."""
    return json.load(open(os.path.join(T10, "data", "forms", f"{it['review_id']}.json"), encoding="utf-8"))


def jev_rh(it, REV=None):
    return jev_call(it["item_id"], {"candidate_study": text(it, "B")}, t10_questions(form(it["review_id"], "rewhol")), "jev_rh")


def jev_rh_s(it, REV):
    q = located_quotes(REV[it["item_id"]], text(it, "B"))
    if not q:
        return dict(item_id=it["item_id"], n_located=0, empty=True)
    rec = jev_call(it["item_id"], {"cited_evidence": numbered(q, "Excerpt")}, t10_questions(form(it["review_id"], "rewhol")), "jev_rh_s")
    rec["n_located"] = len(q); return rec


_JC = None


def checklist(it):
    """Jev's own answers to the compiled factual questions (pass 1, whole paper), as a findings list. Nothing from the
    reviewer is included."""
    global _JC
    if _JC is None:
        _JC = jsonl_index(os.path.join(RAW, "jev_comp.jsonl"))
    ans = _JC[it["item_id"]]["answers"]; f = form(it["review_id"]); lines = []
    for c in f["criteria"]:
        for q in c["questions"]:
            p = ans[q["id"]]["probabilities"]; k = max(p, key=p.get)
            lines.append(f"- {q['question']} -> {k.replace('_', ' ')} ({p[k]:.2f})")
    return "\n".join(lines)


def jev_scaf(it, REV=None):
    """Iteration 6: the holistic form (whole-decision question kept), with the paper PLUS Jev's own checklist findings
    from the compiled factual questions as its state."""
    return jev_call(it["item_id"], {"candidate_study": text(it, "B"), "checklist_findings": checklist(it)},
                    t10_questions(hol_form(it)), "jev_scaf")


def jev_comp(it, REV=None):
    return jev_call(it["item_id"], {"candidate_study": text(it, "B")}, cfm.jev_questions(form(it["review_id"])), "jev_comp")


def jev_comp_s(it, REV, skip=None, stage="jev_comp_s"):
    q = located_quotes(REV[it["item_id"]], text(it, "B"), skip)
    if not q:
        return dict(item_id=it["item_id"], n_located=0, empty=True)
    rec = jev_call(it["item_id"], {"cited_evidence": numbered(q, "Excerpt")}, cfm.jev_questions(form(it["review_id"])), stage)
    rec["n_located"] = len(q); return rec


def jev_comp_r(it, REV, skip=None, stage="jev_comp_r"):
    s = rationale_sentences(REV[it["item_id"]], skip)
    if not s:
        return dict(item_id=it["item_id"], empty=True)
    return jev_call(it["item_id"], {"stated_reasoning": numbered(s, "Statement")}, cfm.jev_questions(form(it["review_id"])), stage)


def jev_verb(it, REV=None):
    return jev_call(it["item_id"], {"candidate_study": text(it, "B")}, cfm.verbatim_questions(form(it["review_id"])), "jev_verb")


# lane: (fn, workers, needs reviewer outputs)
LANES = {"jev_comp": (jev_comp, 6, False), "jev_comp_s": (jev_comp_s, 6, True), "jev_comp_r": (jev_comp_r, 6, True),
         "jev_verb": (jev_verb, 6, False), "jev_hol_r": (jev_hol_r, 6, True), "jev_lhol": (jev_lhol, 6, False),
         "jev_rh": (jev_rh, 6, False), "jev_rh_s": (jev_rh_s, 6, True), "jev_scaf": (jev_scaf, 6, False)}


def reviewer_outputs():
    return {k: v for k, v in jsonl_index(os.path.join(T10RAW, "reviewer.jsonl")).items() if "decision" in v}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    items = load_items()
    for lane in args:
        fn, workers, needs_r = LANES[lane]
        roles = set(opt["roles"].split(",")) if "roles" in opt else None
        todo_items = [it for it in items if (not roles or it["role"] in roles)
                      and ("reviews" not in opt or it["review_id"] in opt["reviews"].split(","))
                      and os.path.exists(os.path.join(DATA, "forms_compiled", f"{it['review_id']}.json"))]
        if "limit" in opt:
            todo_items = todo_items[:: max(1, len(todo_items) // int(opt["limit"]))][:int(opt["limit"])]
        REV = reviewer_outputs() if needs_r else None
        if needs_r:
            todo_items = [it for it in todo_items if it["item_id"] in REV]
        path = os.path.join(RAW, f"{lane}.jsonl")
        done = {k for k, v in jsonl_index(path).items() if "error" not in v}
        todo = [it for it in todo_items if it["item_id"] not in done]
        print(lane, "todo", len(todo), "of", len(todo_items), flush=True)
        call = (lambda it, fn=fn: fn(it, REV)) if needs_r else (lambda it, fn=fn: fn(it))
        with cf.ThreadPoolExecutor(workers) as ex:
            for i, rec in enumerate(ex.map(call, todo)):
                append_jsonl(path, rec)
                if "error" in rec or i % 100 == 0:
                    print(lane, i, rec["item_id"], str(rec.get("error", "ok"))[:200], flush=True)
