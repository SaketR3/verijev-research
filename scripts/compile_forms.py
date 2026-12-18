import json, os, re, sys
import concurrent.futures as cf
from common import DATA, T10, HAIKU, luna, haiku, parse_json, load_json

TYPES = ["design_feature", "population", "category", "numeric", "count", "publication", "residual"]

BASE = """You convert a systematic review's published eligibility criteria into a verification form for a decision
model. The decision model reads one candidate study and answers each question independently (questions cannot see each
other); every answer is one of: yes / no / not_reported.
Rules:
1. Find every ELIGIBILITY criterion the review states: a condition a study must meet to be included, or one that makes
   it excluded. In Cochrane reviews these are usually under 'Types of studies', 'Types of participants' and 'Types of
   interventions' (including comparators). The following are NOT eligibility criteria and must be left out unless the
   text explicitly says that studies failing them were excluded: outcome lists ('Types of outcome measures', primary or
   secondary outcomes, time points), definitions used for analysis, subgroup or sensitivity analysis plans, and
   statements about data handling. Do not add criteria. When unsure whether a sentence is an eligibility criterion,
   leave it out. Most reviews have 3 to 8 eligibility criteria.
   Ignore purely procedural rules that cannot be judged from the study itself (search dates, duplicates, databases)
   unless they restrict publication type, language or year. Questions must be answerable from a study report.
2. {granularity}
3. {wording}
4. Give every criterion a logic formula over its question ids using AND, OR, NOT and parentheses. The formula is TRUE
   when the criterion is MET. For an inclusion criterion, MET = the study satisfies it. For an exclusion criterion,
   MET = the exclusion applies (the study must be excluded).
5. Give every question a type, one of: design_feature (study design / allocation / comparison group / follow-up
   structure), population (who the participants are), category (whether something belongs to a listed set, e.g. an
   intervention class), numeric (a threshold on a reported number, e.g. age, sample size, duration), count (number of
   arms, time points, sessions), publication (publication type, language, year, venue), residual (a judgment that
   applies a definition and cannot be split into observable facts).
Return JSON only:
{{"criteria": [{{"id": "c1", "kind": "inclusion" or "exclusion", "source": "<the criterion as published>",
   "logic": "c1q1 AND (c1q2 OR c1q3)",
   "questions": [{{"id": "c1q1", "type": "<type>", "question": "<one literal question about the study>",
                  "yes": "<what counts as yes>", "no": "<what counts as no>"}}]}}]}}
Question ids must be <criterion id>q<n>."""

VARIANTS = {
    "compiled": dict(
        granularity="Split each criterion into 1 to 4 factual yes/no questions, each about ONE observable thing a paper "
                    "would report (who was studied, how participants were allocated, what was compared, what was "
                    "measured and when). A criterion that cannot be split gets ONE residual question.",
        wording="REWORD every question in operational language. Do NOT reuse the protocol's key terms where an "
                "operational description is possible: describe what the paper would actually say (e.g. instead of "
                "'Is it a controlled trial?' ask 'Is there a group of participants who did not receive the intervention "
                "and whose outcomes are compared with those who did?'). Phrase every question positively (yes = the "
                "thing is present)."),
    "decomp": dict(
        granularity="Split each criterion into 1 to 4 factual yes/no questions, each about ONE observable thing. A "
                    "criterion that cannot be split gets ONE residual question.",
        wording="KEEP the protocol's own wording: build each question from the criterion's own words and key terms, "
                "changing only what is needed to make it a yes/no question."),
    "holreword": dict(
        granularity="Write exactly ONE question per criterion (do not split criteria); its logic is just that question.",
        wording="REWORD the question in operational language, avoiding the protocol's key terms where an operational "
                "description is possible, and phrase it positively (yes = the thing is present)."),
}


def _check(f):
    assert 1 <= len(f["criteria"]) <= 30
    for i, c in enumerate(f["criteria"]):
        assert c["kind"] in ("inclusion", "exclusion")
        old = c["id"]; c["id"] = f"c{i + 1}"
        ids = []
        for j, q in enumerate(c["questions"]):
            new = f"c{i + 1}q{j + 1}"
            c["logic"] = re.sub(rf"\b{re.escape(q['id'])}\b", "§" + new, c["logic"])
            q["id"] = new; ids.append(new)
            if q.get("type") not in TYPES:
                q["type"] = "residual"
        c["logic"] = c["logic"].replace("§", "")
        evaluate(c["logic"], {k: 0.5 for k in ids})      # parses and only uses its own ids
    return f


def compile_review(rv, variant):
    v = VARIANTS[variant]
    sys_p = BASE.format(**v)
    user = f"Review title: {rv['title']}\n\nPublished eligibility criteria (verbatim):\n{rv['criteria'][:12000]}"
    err = None
    for attempt in range(4):
        try:
            return _check(luna(sys_p, user, f"compile_{variant}"))
        except (ValueError, KeyError, AssertionError, TypeError) as e:
            err = e
    raise RuntimeError(f"compile failed {rv['review_id']} {variant}: {err}")


# ------------------------------------------------------------------ probabilistic logic (independence assumption)
def _tokens(s):
    s = s.replace("&&", " AND ").replace("||", " OR ")
    s = re.sub(r"\b(and|or|not)\b", lambda m: m.group(1).upper(), s, flags=re.I)
    return re.findall(r"\(|\)|AND|OR|NOT|c\d+q\d+", s)


def evaluate(logic, p):
    """P(formula TRUE) from P(yes) per question, treating questions as independent."""
    toks = _tokens(logic); pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1; return toks[pos[0] - 1]

    def atom():
        t = take()
        if t == "(":
            v = expr_or(); assert take() == ")"; return v
        if t == "NOT":
            return 1 - atom()
        assert t in p, f"unknown id {t}"
        return p[t]

    def expr_and():
        v = atom()
        while peek() == "AND":
            take(); v *= atom()
        return v

    def expr_or():
        v = expr_and()
        while peek() == "OR":
            take(); w = expr_and(); v = 1 - (1 - v) * (1 - w)
        return v

    v = expr_or(); assert pos[0] == len(toks), f"trailing tokens in {logic}"
    return v


def criterion_met(c, pyes):
    return evaluate(c["logic"], pyes)


def p_include(form, pyes):
    """P(include) = prod over inclusion criteria P(met) x prod over exclusion criteria (1 - P(met))."""
    v = 1.0
    for c in form["criteria"]:
        m = criterion_met(c, pyes)
        v *= m if c["kind"] == "inclusion" else 1 - m
    return v


def jev_questions(form):
    return {q["id"]: {"type": "choice", "instructions": q["question"],
                      "criteria": {"yes": q["yes"], "no": q["no"],
                                   "not_reported": "The text does not give enough information to answer."}}
            for c in form["criteria"] for q in c["questions"]}


def verbatim_questions(form):
    """Drift monitor: each criterion as ONE question in the protocol's own words (as published)."""
    return {c["id"]: {"type": "choice",
                      "instructions": ("Does this exclusion criterion apply to the study (should it be excluded for "
                                       "this reason)? " if c["kind"] == "exclusion" else
                                       "Does the study meet this inclusion criterion? ") + c["source"],
                      "criteria": {"yes": "Yes, as the criterion is written.", "no": "No.",
                                   "not_reported": "The text does not give enough information to answer."}}
            for c in form["criteria"]}


# ------------------------------------------------------------------ T10-style holistic forms (baseline only)
def forms_lunahol(rv):
    """T10's exact holistic-form prompt (criteria + one whole-decision question), drafted by GPT-5.6 Luna instead of
    Haiku, so the reviewer's own model never writes the verifier's form (iteration 3)."""
    sys.path.insert(0, os.path.join(T10, "scripts"))
    from forms import FORM_SYSTEM
    user = f"Review title: {rv['title']}\n\nReview objectives: (not given)\n\nPublished eligibility criteria (verbatim):\n{rv['criteria'][:12000]}"
    for attempt in range(4):
        try:
            f = luna(FORM_SYSTEM + "\nReturn a JSON object.", user, "form_lunahol")
            assert 1 <= len(f["criteria"]) <= 10 and "final" in f
            for i, c in enumerate(f["criteria"]):
                c["id"] = f"c{i + 1}"; assert c["kind"] in ("inclusion", "exclusion")
            return f
        except (ValueError, KeyError, AssertionError, TypeError):
            continue
    raise RuntimeError("lunahol form failed " + rv["review_id"])


REWORD_RULE = """
REWORDING RULE (this form is used to check another screener, who reads the criteria in their published wording):
- Write every 'instructions', 'met', 'not_met', 'not_reported' text and the final question in OPERATIONAL language:
  describe what a study report would actually say, and do NOT reuse the protocol's key terms where an operational
  description is possible (e.g. instead of 'Is it a controlled trial?' ask 'Is there a group of participants who did
  not receive the intervention and whose outcomes are compared with those who did?').
- Keep the exact scope of each criterion: rewording must not make a criterion broader or narrower. Where the protocol
  lists alternatives (e.g. 'randomised trials or longitudinal studies'), keep every alternative.
- Keep one question per criterion (do not split criteria further than the instructions above require) and keep the
  final whole-decision question, restating every criterion compactly in the same operational language."""


def forms_rewhol(rv):
    """Iteration 5: T10's holistic form structure (criteria + whole-decision question), drafted by Luna and deliberately
    REWORDED in operational language, not decomposed into atoms and not combined by a program."""
    sys.path.insert(0, os.path.join(T10, "scripts"))
    from forms import FORM_SYSTEM
    user = f"Review title: {rv['title']}\n\nReview objectives: (not given)\n\nPublished eligibility criteria (verbatim):\n{rv['criteria'][:12000]}"
    for attempt in range(4):
        try:
            f = luna(FORM_SYSTEM + REWORD_RULE + "\nReturn a JSON object.", user, "form_rewhol")
            assert 1 <= len(f["criteria"]) <= 12 and "final" in f
            for i, c in enumerate(f["criteria"]):
                c["id"] = f"c{i + 1}"; assert c["kind"] in ("inclusion", "exclusion")
            return f
        except (ValueError, KeyError, AssertionError, TypeError):
            continue
    raise RuntimeError("rewhol form failed " + rv["review_id"])


def form(rid, variant="compiled"):
    return json.load(open(os.path.join(DATA, f"forms_{variant}", f"{rid}.json"), encoding="utf-8"))


if __name__ == "__main__":
    variant = sys.argv[1]
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else None
    R = load_json("reviews.json")
    out = os.path.join(DATA, f"forms_{variant}"); os.makedirs(out, exist_ok=True)
    todo = [rv for rid, rv in R.items() if (not only or rid in only or rv["role"] in only)
            and not os.path.exists(os.path.join(out, f"{rid}.json"))]
    if variant == "t10":   # T10's own holistic forms, copied verbatim
        for rv in todo:
            json.dump(json.load(open(os.path.join(T10, "data", "forms", f"{rv['review_id']}.json"), encoding="utf-8")),
                      open(os.path.join(out, f"{rv['review_id']}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        todo = []
    fn = (forms_lunahol if variant == "lunahol" else forms_rewhol if variant == "rewhol"
          else (lambda rv: compile_review(rv, variant)))

    def one(rv):
        try:
            f = fn(rv)
            json.dump(f, open(os.path.join(out, f"{rv['review_id']}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            return rv["review_id"], sum(len(c.get("questions", [1])) for c in f["criteria"])
        except Exception as e:
            return rv["review_id"], f"ERROR {e}"

    with cf.ThreadPoolExecutor(8) as ex:
        for rid, n in ex.map(one, todo):
            print(variant, rid, n, flush=True)
