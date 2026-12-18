import collections, json, math, os, random, re, sys
import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import DATA, RAW, RESULTS, LOGS, T10, PRICE, load_items, load_json, jsonl_index, read_jsonl
import compile_forms as cfm

DELTA, B = 0.10, int(os.environ.get("BOOT", 500))
EPS = 0.10
EPS_EXCL_GRID = (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.20)
BUDGET = 0.10
N_MIN, N_GROUP = 30, 60
rng = np.random.default_rng(598)
R = load_json("reviews.json")
T10RAW = os.path.join(T10, "results", "raw")
TYPES = cfm.TYPES


def clip(p):
    return np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)


def logit(p):
    p = clip(p); return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------- logic trees (parsed once)
def parse(logic):
    toks = cfm._tokens(logic); pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1; return toks[pos[0] - 1]

    def atom():
        t = take()
        if t == "(":
            v = e_or(); take(); return v
        if t == "NOT":
            return ("not", atom())
        return ("q", t)

    def e_and():
        v = [atom()]
        while peek() == "AND":
            take(); v.append(atom())
        return v[0] if len(v) == 1 else ("and", v)

    def e_or():
        v = [e_and()]
        while peek() == "OR":
            take(); v.append(e_and())
        return v[0] if len(v) == 1 else ("or", v)

    return e_or()


def ev(t, p):
    k = t[0]
    if k == "q":
        return p[t[1]]
    if k == "not":
        return 1 - ev(t[1], p)
    if k == "and":
        v = 1.0
        for s in t[1]:
            v = v * ev(s, p)
        return v
    v = 1.0
    for s in t[1]:
        v = v * (1 - ev(s, p))
    return 1 - v


class Form:
    """Compiled form with parsed logic; fallback criteria (drift monitor) use the verbatim one-question answer."""

    def __init__(self, rid, variant="compiled"):
        self.f = cfm.form(rid, variant)
        self.crit = [(c["id"], c["kind"], parse(c["logic"]), [q["id"] for q in c["questions"]]) for c in self.f["criteria"]]
        self.qtype = {q["id"]: q["type"] for c in self.f["criteria"] for q in c["questions"]}
        self.ctype = {c["id"]: collections.Counter(q["type"] for q in c["questions"]).most_common(1)[0][0]
                      for c in self.f["criteria"]}
        self.fallback = set()

    def crit_met(self, py, pverb=None):
        out = {}
        for cid, kind, tree, qs in self.crit:
            if cid in self.fallback and pverb is not None and cid in pverb:
                out[cid] = pverb[cid]
            else:
                out[cid] = ev(tree, py)
        return out

    def p_inc(self, py, pverb=None):
        m = self.crit_met(py, pverb); v = 1.0
        for cid, kind, _, _ in self.crit:
            v *= m[cid] if kind == "inclusion" else 1 - m[cid]
        return v

    def deciding(self, py, rdec, pverb=None):
        """The criterion that decides the reviewer's decision: for include, the least-satisfied criterion; for exclude,
        the most-failed one (same thing: lowest P(satisfied)). Returns (criterion id, its type)."""
        m = self.crit_met(py, pverb)
        sat = {cid: (m[cid] if kind == "inclusion" else 1 - m[cid]) for cid, kind, _, _ in self.crit}
        cid = min(sat, key=sat.get)
        return cid, ("residual" if cid in self.fallback else self.ctype[cid])


_forms = {}


def form(rid, v="compiled"):
    if (rid, v) not in _forms:
        _forms[(rid, v)] = Form(rid, v)
    return _forms[(rid, v)]


def yes(ans):
    return {q: a["probabilities"].get("yes", 0.0) for q, a in ans.items()}


def nr(ans):
    return {q: a["probabilities"].get("not_reported", 0.0) for q, a in ans.items()}


# ---------------------------------------------------------------- T10 holistic scores (baselines T9 / T10)
def decide_scores(answers, f, rdec):
    p_inc = answers["final"]["probabilities"]["include"]
    allpass, fails = 1.0, []
    for c in f["criteria"]:
        pr = answers[c["id"]]["probabilities"]
        if c["kind"] == "inclusion":
            allpass *= pr.get("met", 0.0); fails.append(pr.get("not_met", 0.0))
        else:
            allpass *= 1 - pr.get("met", 0.0); fails.append(pr.get("met", 0.0))
    p_fail = 1 - np.prod([1 - x for x in fails])
    return float(p_inc if rdec else 1 - p_inc), float(allpass if rdec else p_fail)


# ---------------------------------------------------------------- rows
def inconsistent(rev):
    js = [c.get("judgment") for c in rev.get("criteria", [])]
    if rev["decision"] == "include":
        return "not_met" in js
    return bool(js) and all(j == "met" for j in js)


def build_rows():
    items = {it["item_id"]: it for it in load_items()}
    L = {l: jsonl_index(os.path.join(RAW, f"{l}.jsonl")) for l in
         ("reviewer", "b3", "b4", "jev_hol", "jev_hol_s", "jev_comp", "jev_comp_s", "jev_comp_r", "jev_verb")}
    T = {l: jsonl_index(os.path.join(T10RAW, f"{l}.jsonl")) for l in ("reviewer", "b2", "b3", "b4", "jev_c", "jev_s")}
    rows, drop = [], collections.Counter()
    global T10AUD
    T10AUD = jsonl_index(os.path.join(T10RAW, "audit.jsonl"))
    for iid, it in items.items():
        t10 = it["source"] == "t10"
        rev = (T["reviewer"] if t10 else L["reviewer"]).get(iid, {})
        jc = L["jev_comp"].get(iid, {})
        if "decision" not in rev:
            drop["no reviewer decision"] += 1; continue
        if "answers" not in jc:
            drop["no compiled Jev output"] += 1; continue
        jh = (T["jev_c"] if t10 else L["jev_hol"]).get(iid, {})
        jhs = (T["jev_s"] if t10 else L["jev_hol_s"]).get(iid, {})
        s3 = (T["b3"] if t10 else L["b3"]).get(iid, {}); s4 = (T["b4"] if t10 else L["b4"]).get(iid, {})
        rdec, y = int(rev["decision"] == "include"), int(it["label"])
        try:
            rconf = min(max(float(rev.get("confidence", 50)) / 100, 0), 1)
        except (TypeError, ValueError):
            rconf = 0.5
        row = dict(item_id=iid, review_id=it["review_id"], source=it["source"], role=it["role"], y=y, rdec=rdec,
                   rc=int(rdec == y), rconf=rconf, text_level=it["text_level"], reason=it.get("reason", ""),
                   review_type=R[it["review_id"]].get("review_type", "unknown"), field=R[it["review_id"]].get("field", ""),
                   rung=R[it["review_id"]].get("rung", 0), incons=int(inconsistent(rev)),
                   py=yes(jc["answers"]), pnr=nr(jc["answers"]),
                   pverb={c: a["probabilities"].get("yes", 0.0) for c, a in L["jev_verb"].get(iid, {}).get("answers", {}).items()})
        js_, jr_ = L["jev_comp_s"].get(iid, {}), L["jev_comp_r"].get(iid, {})
        row["py_s"] = yes(js_["answers"]) if "answers" in js_ else ({} if js_.get("empty") else None)
        row["py_r"] = yes(jr_["answers"]) if "answers" in jr_ else ({} if jr_.get("empty") else None)
        for k in ("py_decomp", "py_holreword", "py_abs", "py_drop_s", "py_drop_r"):
            row[k] = None
        if "answers" in jh:
            fh = (json.load(open(os.path.join(T10, "data", "forms", f"{it['review_id']}.json"), encoding="utf-8")) if t10
                  else cfm.form(it["review_id"], "t10"))
            row["pc_hol"], row["pc_hol_rule"] = decide_scores(jh["answers"], fh, rdec)
            row["p_inc_hol"] = jh["answers"]["final"]["probabilities"]["include"]
            if jhs.get("empty"):
                row["ps_hol"] = 0.0
            elif "answers" in jhs:
                row["ps_hol"] = decide_scores(jhs["answers"], fh, rdec)[1]
        row["sdec"] = int(s3["decision"] == "include") if "decision" in s3 else None
        row["b4"] = min(max(float(s4["p_correct"]) / 100, 0), 1) if "p_correct" in s4 else None
        row["audit"] = T10AUD.get(iid, {}).get("category")
        rows.append(row)
    return rows, drop


# ---------------------------------------------------------------- drift monitor (label-free at deployment)
def drift_stats(rows):
    """Per (review, criterion): asymmetry = (compiled stricter - compiled looser) / n over the review's items, where
    'stricter' = the compiled criterion is less satisfied than the verbatim one-question answer."""
    st = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if not r["pverb"]:
            continue
        f = form(r["review_id"]); f_fb = f.fallback; f.fallback = set()
        m = f.crit_met(r["py"]); f.fallback = f_fb
        for cid, kind, _, _ in f.crit:
            if cid not in r["pverb"]:
                continue
            sc = m[cid] if kind == "inclusion" else 1 - m[cid]
            sv = r["pverb"][cid] if kind == "inclusion" else 1 - r["pverb"][cid]
            s = st[(r["review_id"], cid)]; s[2] += 1
            if sc < 0.5 <= sv:
                s[0] += 1
            elif sv < 0.5 <= sc:
                s[1] += 1
    return {k: ((a - b) / n, n) for k, (a, b, n) in st.items() if n}


def apply_drift(rows, thr, n_min=8):
    S = drift_stats(rows)
    for (rid, cid), (asym, n) in S.items():
        f = form(rid)
        if n >= n_min and abs(asym) >= thr:
            f.fallback.add(cid)
        else:
            f.fallback.discard(cid)
    flagged = collections.Counter(rid for (rid, cid), (a, n) in S.items() if n >= n_min and abs(a) >= thr)
    return S, flagged


# ---------------------------------------------------------------- per-type calibration through the logic
def _code(t, idx):
    k = t[0]
    if k == "q":
        return f"v[:,{idx[t[1]]}]"
    if k == "not":
        return f"(1-{_code(t[1], idx)})"
    if k == "and":
        return "(" + "*".join(_code(s, idx) for s in t[1]) + ")"
    return "(1-" + "*".join(f"(1-{_code(s, idx)})" for s in t[1]) + ")"


_fn_cache = {}


def review_fn(rid):
    """Generated numpy function v (items x inputs) -> P(include); inputs = compiled questions, then one verbatim input
    per drift-fallback criterion (typed residual)."""
    f = form(rid); key = (rid, frozenset(f.fallback))
    if key in _fn_cache:
        return _fn_cache[key]
    inputs = [q for _, _, _, qs in f.crit for q in qs] + [f"V:{cid}" for cid, *_ in f.crit if cid in f.fallback]
    idx = {q: i for i, q in enumerate(inputs)}
    terms = []
    for cid, kind, tree, qs in f.crit:
        e = f"v[:,{idx['V:' + cid]}]" if cid in f.fallback else _code(tree, idx)
        terms.append(e if kind == "inclusion" else f"(1-{e})")
    fn = eval("lambda v: " + ("*".join(terms) if terms else "np.ones(len(v))"), {"np": np})
    tidx = [TYPES.index("residual") if q.startswith("V:") else TYPES.index(f.qtype.get(q, "residual")) for q in inputs]
    _fn_cache[key] = (fn, inputs, tidx)
    return _fn_cache[key]


def _inp(r, key, q):
    if q.startswith("V:"):
        return r["pverb"].get(q[2:], 0.5)
    return r[key].get(q, 0.5)


class TypeCal:
    """q' = sigmoid(a_t * logit(q) + b_t) per question type t, shared across reviews; fit by maximising the likelihood
    of the expert include/exclude labels after passing calibrated answers through each review's logic."""

    def __init__(self, rows, key="py"):
        self.key = key
        self.types = TYPES
        x0 = np.r_[np.ones(len(TYPES)), np.zeros(len(TYPES))]
        rs = [r for r in rows if r.get(key)]
        # vectorised: per review, one matrix of logits (items x inputs) and one generated logic function
        blocks = []
        for rid, grp in by_review(rs).items():
            fn, inputs, tidx = review_fn(rid)
            Lg = np.array([[logit(_inp(r, key, i)) for i in inputs] for r in grp], float).reshape(len(grp), len(inputs))
            blocks.append((fn, Lg, np.array(tidx, int), np.array([r["y"] for r in grp], float)))
        ycat = np.concatenate([b[3] for b in blocks]); nT = len(TYPES)

        def nll(th):
            a, b = th[:nT], th[nT:]
            p = clip(np.concatenate([fn(sig(a[ti] * Lg + b[ti])) for fn, Lg, ti, _ in blocks]))
            return -np.mean(ycat * np.log(p) + (1 - ycat) * np.log(1 - p)) + 1e-3 * np.sum((th - x0) ** 2)

        res = minimize(nll, x0, method="L-BFGS-B", bounds=[(0.05, 5)] * nT + [(-6, 6)] * nT, options=dict(maxiter=300))
        self.th = res.x

    def q(self, r, key=None):
        py = r[key or self.key]; f = form(r["review_id"])
        a = dict(zip(self.types, self.th[:len(self.types)])); b = dict(zip(self.types, self.th[len(self.types):]))
        out = {}
        for qid, v in py.items():
            t = f.qtype.get(qid, "residual")
            out[qid] = float(sig(a[t] * logit(v) + b[t]))
        return out

    def p_inc(self, r, key=None):
        key = key or self.key; fn, inputs, ti = review_fn(r["review_id"]); ti = np.array(ti, int)
        Lg = np.array([[logit(_inp(r, key, i)) for i in inputs]], float).reshape(1, len(inputs))
        nT = len(TYPES)
        return float(fn(sig(self.th[:nT][ti] * Lg + self.th[nT:][ti]))[0])


def compute_scores(rows, tc):
    for r in rows:
        f = form(r["review_id"])
        pi = tc.p_inc(r); r["p_inc_c"] = pi
        r["pc"] = pi if r["rdec"] else 1 - pi
        r["dec_crit"], r["dec_type"] = f.deciding(tc.q(r), r["rdec"], r["pverb"] if f.fallback else None)
        # support: cited quotes (P_S), rationale (P_R), absence (A)
        def sup(key):
            v = r.get(key)
            if v is None:
                return np.nan
            if v == {}:
                return 0.0 if key in ("py_s", "py_drop_s") else 1.0     # no located quote -> no support; no rationale -> neutral
            p = tc.p_inc(r, key); return p if r["rdec"] else 1 - p
        r["ps"] = sup("py_s"); r["pr"] = sup("py_r")
        r["ps_drop"] = sup("py_drop_s"); r["pr_drop"] = sup("py_drop_r")
        if r["incons"]:
            r["pr"] = 0.0
        # absence: an exclusion resting only on 'not reported' judgments is supported only if the whole paper also
        # leaves some inclusion criterion unreported (Jev's not_reported mass on that criterion's questions)
        r["pa"] = 1.0
        if r["rdec"] == 0 and r.get("absence_only"):
            r["pa"] = max((max(r["pnr"].get(q, 0) for q in qs) for cid, kind, _, qs in f.crit if kind == "inclusion"),
                          default=1.0)
        r["S"] = float(np.nanmin([r["ps"], r["pr"], r["pa"]]))


# ---------------------------------------------------------------- calibrators, LTT
LAM_GRID = np.round(np.arange(1.0, 0.0, -0.005), 3)


def ltt(score, correct, eps, delta=DELTA):
    best = np.inf
    for lam in LAM_GRID:
        m = score >= lam
        n, k = int(m.sum()), int((1 - correct[m]).sum())
        if n < N_MIN:
            continue
        if binom.cdf(k, n, eps) <= delta:
            best = lam
        else:
            break
    return float(best)


class Mono2D:
    """Monotone combination g(P_C, S) = sigmoid(w1 logit P_C + w2 logit S + b) with w >= 0 (refit without a
    feature whose weight comes out negative), so lower support can never raise the score."""

    def __init__(self, X, y):
        self.cols = [0, 1]
        for _ in range(2):
            m = LogisticRegression(C=1e4).fit(logit(X[:, self.cols]), y)
            neg = [c for c, w in zip(self.cols, m.coef_[0]) if w < 0]
            if not neg:
                break
            self.cols = [c for c in self.cols if c not in neg] or [0]
        self.m = m

    def __call__(self, X):
        return self.m.predict_proba(logit(X[:, self.cols]))[:, 1]


def A(rows, k):
    return np.array([np.nan if r.get(k) is None else r[k] for r in rows], dtype=float)


class Iso:
    def __init__(self, x, y):
        self.m = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(x, y)

    def __call__(self, x):
        return self.m.predict(x)


def group_of(r, groups):
    g = (r["dec_type"], r["rdec"])
    return g if g in groups else ("pooled", r["rdec"])


class Ours:
    """Frozen on calibration: per-type calibration, drift thresholds, g(P_C, S), Mondrian LTT per (type, class)."""

    def __init__(self, cal, eps_inc=EPS, eps_excl=EPS, use_S=True, mondrian=True):
        self.use_S, self.mondrian = use_S, mondrian
        X = np.c_[A(cal, "pc"), A(cal, "S") if use_S else A(cal, "pc")]
        self.g = Mono2D(X, A(cal, "rc"))
        s = self.score(cal)
        cnt = collections.Counter((r["dec_type"], r["rdec"]) for r in cal)
        self.groups = {g for g, n in cnt.items() if n >= N_GROUP} if mondrian else set()
        self.tau = {}
        for g in self.groups | {("pooled", 0), ("pooled", 1)}:
            idx = np.array([group_of(r, self.groups) == g for r in cal])
            eps = eps_inc if g[1] == 1 else eps_excl
            self.tau[g] = ltt(s[idx], A(cal, "rc")[idx], eps) if idx.any() else np.inf

    def score(self, rows):
        return self.g(np.c_[A(rows, "pc"), A(rows, "S") if self.use_S else A(rows, "pc")])

    def certified(self, rows):
        s = self.score(rows)
        return np.array([s[i] >= self.tau[group_of(r, self.groups)] for i, r in enumerate(rows)])


class Single:
    def __init__(self, cal, key, eps=EPS, kind="iso"):
        ok = ~np.isnan(A(cal, key)); self.key = key
        self.c = Iso(A(cal, key)[ok], A(cal, "rc")[ok])
        self.tau = ltt(self.c(np.nan_to_num(A(cal, key)[ok])), A(cal, "rc")[ok], eps)

    def score(self, rows):
        return self.c(np.nan_to_num(A(rows, self.key), nan=0.0))

    def certified(self, rows):
        return self.score(rows) >= self.tau


class Combo:
    def __init__(self, cal, keys, eps=EPS):
        self.keys = keys
        X = np.c_[tuple(np.nan_to_num(A(cal, k)) for k in keys)]
        self.m = LogisticRegression(C=1e4).fit(logit(X), A(cal, "rc"))
        self.tau = ltt(self.score(cal), A(cal, "rc"), eps)

    def score(self, rows):
        return self.m.predict_proba(logit(np.c_[tuple(np.nan_to_num(A(rows, k)) for k in self.keys)]))[:, 1]

    def certified(self, rows):
        return self.score(rows) >= self.tau


class Agree:
    def __init__(self, extra=None):
        self.extra = extra

    def certified(self, rows):
        c = np.array([r["sdec"] is not None and r["sdec"] == r["rdec"] for r in rows])
        return c & self.extra.certified(rows) if self.extra else c


class All:
    def certified(self, rows):
        return np.ones(len(rows), bool)


# ---------------------------------------------------------------- metrics
def auc(y, s):
    y, s = np.asarray(y, float), np.asarray(s, float); ok = ~np.isnan(s)
    return float(roc_auc_score(y[ok], s[ok])) if 0 < y[ok].sum() < ok.sum() else float("nan")


def phi(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def basic(rows, M):
    if not rows:
        return {}
    cert = M.certified(rows); rc = A(rows, "rc"); err = rc == 0
    return dict(n=len(rows), coverage=float(cert.mean()), n_cert=int(cert.sum()),
                err_cert=float(1 - rc[cert].mean()) if cert.any() else float("nan"),
                p_cert_given_err=float(cert[err].mean()) if err.any() else float("nan"),
                missed_cert=int(((A(rows, "y") == 1) & (A(rows, "rdec") == 0) & cert).sum()))


def by_review(rows):
    d = collections.defaultdict(list)
    for r in rows:
        d[r["review_id"]].append(r)
    return d


def boot(rows, fn, nb=B):
    br = by_review(rows); revs = list(br); vals = []
    for _ in range(nb):
        s = [r for rv in rng.choice(revs, len(revs)) for r in br[rv]]
        try:
            v = fn(s)
        except Exception:
            v = None
        if v is not None and not np.isnan(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def routing(rows, M):
    """Verifier verdict + routing outside it. Certified -> reviewer's answer; flagged include -> data extraction
    (stays included); flagged exclude -> human (scored as resolved correctly)."""
    cert = M.certified(rows); y, rdec = A(rows, "y"), A(rows, "rdec"); n = len(rows)
    fx = (~cert) & (rdec == 0); fi = (~cert) & (rdec == 1)
    final = np.where(fx, y, rdec)
    return dict(escalations_per100=float(100 * fx.mean()), flagged_incl_per100=float(100 * fi.mean()),
                final_error=float((final != y).mean()), missed_studies=int(((y == 1) & (final == 0)).sum()),
                missed_per100=float(100 * ((y == 1) & (final == 0)).mean()),
                extra_reads=int(((y == 0) & (final == 1)).sum()),
                recall=float(((final == 1) & (y == 1)).sum() / max(1, (y == 1).sum())))


def indep(rows, key_dec):
    """Same-wrong-answer rate (verifier's own decision equals the reviewer's wrong one) and phi of error indicators."""
    rs = [r for r in rows if r.get(key_dec) is not None]
    vd = np.array([r[key_dec] for r in rs], float); rd, y = A(rs, "rdec"), A(rs, "y")
    err = rd != y
    return dict(same_wrong=float(np.mean(vd[err] == rd[err])) if err.any() else float("nan"),
                phi=phi(rd != y, vd != y), verifier_acc=float(np.mean(vd == y)))


# ---------------------------------------------------------------- main
def main():
    rows, drop = build_rows()
    # absence-only exclusions (reviewer excluded with no 'not_met' judgment)
    REV = jsonl_index(os.path.join(T10RAW, "reviewer.jsonl"))
    for r in rows:
        js = [c.get("judgment") for c in REV[r["item_id"]].get("criteria", [])]
        r["absence_only"] = r["rdec"] == 0 and "not_met" not in js and "not_reported" in js
    for r in rows:   # T10's split: calibration pool / held-out test
        r["role"] = "test" if r["role"] == "t10dev" else r["role"]
    cal = [r for r in rows if r["role"] == "calib"]; test = [r for r in rows if r["role"] == "test"]
    dev = [r for r in rows if r["role"] == "t10dev"] or test
    M = dict(dropped=dict(drop), n=dict(calib=len(cal), test=len(test), dev=len(dev)))

    # 1. drift-monitor threshold: chosen on calibration (labels allowed there) as the asymmetry cut that maximises
    #    calibration accuracy of the calibrated compiled decision; then frozen and applied label-free to every review.
    best = None
    apply_drift(cal, 9.9); tc0 = TypeCal(cal)          # one fit without fallbacks, reused to score each threshold
    for thr in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 9.9):
        apply_drift(cal, thr)
        acc = np.mean([(tc0.p_inc(r) >= 0.5) == r["y"] for r in cal])
        if best is None or acc > best[1] + 1e-9:
            best = (thr, acc)
    THR = best[0]; M["drift_threshold"] = THR
    S_all, flagged = apply_drift(rows, THR)
    M["drift"] = dict(criteria_flagged={k: v for k, v in flagged.items()},
                      share_criteria_flagged=float(np.mean([n >= 8 and abs(a) >= THR for a, n in S_all.values()])))
    tc = TypeCal(cal); M["type_calibration"] = dict(zip([f"a_{t}" for t in TYPES] + [f"b_{t}" for t in TYPES], map(float, tc.th)))
    compute_scores(rows, tc)

    # 2. methods (all fit on calibration only)
    eps_excl = None
    for e in EPS_EXCL_GRID:
        O = Ours(cal, EPS, e)
        c = O.certified(cal); share = float(((~c) & (A(cal, "rdec") == 0)).mean())
        if share <= BUDGET:
            eps_excl = e; break
    M["eps_excl_chosen"] = eps_excl
    methods = {"B0": All(), "B1": Single(cal, "rconf"), "B3": Agree(), "B4": Single(cal, "b4"),
               "T9": Single(cal, "pc_hol"), "T10": Combo(cal, ("pc_hol", "ps_hol"))}
    methods["B5"] = Agree(methods["T9"])
    methods["Ours"] = Ours(cal)                                     # eps = 10% for every group (headline)
    methods["Ours_routed"] = Ours(cal, EPS, eps_excl or 0.20)       # exclusions at the budget-meeting eps
    methods["Ours_noS"] = Ours(cal, use_S=False)
    methods["Ours_noMondrian"] = Ours(cal, mondrian=False)
    M["groups"] = sorted(map(str, methods["Ours"].groups))
    M["tau"] = {str(k): v for k, v in methods["Ours"].tau.items()}
    # ablation: support components
    for comp in ("ps", "pr", "pa"):
        keep = {"ps": "ps", "pr": "pr", "pa": "pa"}
        for r in rows:
            r["_S"] = r["S"]; v = [r[k] for k in ("ps", "pr", "pa") if k != comp and not np.isnan(r[k])]; r["S"] = float(min(v)) if v else 1.0
        methods[f"Ours_no_{comp}"] = Ours(cal)
        for r in rows:
            r[f"S_no_{comp}"] = r["S"]; r["S"] = r["_S"]
    # (scores of the no-component variants must be evaluated with their own S)
    def certified_variant(name, rs):
        if name.startswith("Ours_no_p"):
            comp = name.split("_")[-1]
            for r in rs:
                r["_S"] = r["S"]; r["S"] = r[f"S_no_{comp}"]
            c = methods[name].certified(rs)
            for r in rs:
                r["S"] = r["_S"]
            return c
        return methods[name].certified(rs)

    class Wrap:
        def __init__(self, n):
            self.n = n

        def certified(self, rs):
            return certified_variant(self.n, rs)

    W = {k: Wrap(k) for k in methods}

    # 3. results per set
    def ev_set(rs, name):
        out = {"methods": {}}
        for k in W:
            b = basic(rs, W[k])
            if k in ("B0", "B1", "B3", "B4", "B5", "T9", "T10", "Ours", "Ours_routed"):
                b["ci_coverage"] = boot(rs, lambda s, k=k: basic(s, W[k])["coverage"])
                b["ci_err_cert"] = boot(rs, lambda s, k=k: basic(s, W[k])["err_cert"])
                b["ci_p_cert_err"] = boot(rs, lambda s, k=k: basic(s, W[k])["p_cert_given_err"])
                b["routing"] = routing(rs, W[k])
            out["methods"][k] = b
        for k in ("B1", "B4", "T9", "T10", "B5"):
            out["methods"][k]["diff_cov_ours"] = boot(rs, lambda s, k=k: basic(s, W["Ours"])["coverage"] - basic(s, W[k])["coverage"])
        # ranking
        out["auroc"] = dict(ours_g=auc(A(rs, "rc"), methods["Ours"].score(rs)), pc_compiled=auc(A(rs, "rc"), A(rs, "pc")),
                            pc_holistic=auc(A(rs, "rc"), A(rs, "pc_hol")), ps=auc(A(rs, "rc"), A(rs, "ps")),
                            pr=auc(A(rs, "rc"), A(rs, "pr")), B4=auc(A(rs, "rc"), A(rs, "b4")), B1=auc(A(rs, "rc"), A(rs, "rconf")))
        out["n"] = len(rs); out["reviewer_error"] = float(1 - A(rs, "rc").mean())
        out["n_reviewer_errors"] = int((A(rs, "rc") == 0).sum()); out["included_rate"] = float(A(rs, "y").mean())
        # independence
        for r in rs:
            r["d_comp"] = int(r["p_inc_c"] >= 0.5)
            r["d_hol"] = None if r.get("p_inc_hol") is None else int(r["p_inc_hol"] >= 0.5)
            fd = form(r["review_id"], "compiled")
            for v in ("decomp", "holreword"):
                py = r.get(f"py_{v}")
                r[f"d_{v}"] = int(Form(r["review_id"], v).p_inc(py) >= 0.5) if py else None
        out["independence"] = {k: indep(rs, f"d_{k}") for k in ("comp", "hol", "decomp", "holreword")}
        out["independence"]["luna_B3"] = indep(rs, "sdec")
        for k in ("comp", "hol", "decomp", "holreword"):
            s = [r for r in rs if r.get(f"d_{k}") is not None]
            if s:
                pk = {"comp": "pc", "hol": "pc_hol"}.get(k)
                if pk:
                    out["independence"][k]["auroc_raw"] = auc(A(s, "rc"), A(s, pk))
                else:
                    vals = []
                    for r in s:
                        p = Form(r["review_id"], k).p_inc(r[f"py_{k}"]); vals.append(p if r["rdec"] else 1 - p)
                    out["independence"][k]["auroc_raw"] = auc(A(s, "rc"), np.array(vals))
                out["independence"][k]["n"] = len(s)
        cert = methods["Ours"].certified(rs)
        # generality: per review type and per deciding question type
        out["by_review_type"] = {t: basic([r for r in rs if r["review_type"] == t], W["Ours"]) for t in sorted({r["review_type"] for r in rs})}
        out["by_dec_type"] = {f"{t}/{'incl' if c else 'excl'}": basic([r for r in rs if r["dec_type"] == t and r["rdec"] == c], W["Ours"])
                              for t, c in sorted({(r["dec_type"], r["rdec"]) for r in rs})}
        out["by_text_level"] = {t: basic([r for r in rs if r["text_level"] == t], W["Ours"]) for t in sorted({r["text_level"] for r in rs})}
        out["per_review"] = {rv: basic(s, W["Ours"]) for rv, s in by_review(rs).items()}
        viol = 0
        for rv, b in out["per_review"].items():
            if b["n_cert"] >= 5:
                k = round(b["err_cert"] * b["n_cert"]); b["p_viol"] = float(1 - binom.cdf(k - 1, b["n_cert"], EPS))
                viol += b["err_cert"] > EPS
        out["per_review_violations"] = viol
        out["certified_errors"] = [dict(item_id=r["item_id"], review_id=r["review_id"], rdec=r["rdec"], y=r["y"],
                                        dec_type=r["dec_type"], text_level=r["text_level"], audit=r.get("audit"),
                                        reason=r.get("reason", "")[:160], pc=r["pc"], S=r["S"])
                                   for r, c in zip(rs, cert) if c and r["rc"] == 0]
        # support detection (I3): original vs one criterion removed (reviewer includes with a drop run)
        d = [r for r in rs if not np.isnan(r.get("ps_drop", np.nan))]
        if d:
            out["I3_drop_auroc"] = dict(n=len(d), ps=auc(np.r_[np.ones(len(d)), np.zeros(len(d))], np.r_[A(d, "ps"), A(d, "ps_drop")]),
                                        pr=auc(np.r_[np.ones(len(d)), np.zeros(len(d))], np.r_[A(d, "pr"), A(d, "pr_drop")]))
        return out

    M["test"] = ev_set(test, "test")
    M["dev_t10"] = ev_set(dev, "dev")
    M["dev_t10_by_field"] = {f: basic([r for r in dev if r["field"] == f], W["Ours"]) for f in sorted({r["field"] for r in dev})}
    M["incons_rate"] = float(np.mean([r["incons"] for r in rows]))
    M["absence_only_excl"] = int(sum(r["absence_only"] for r in rows))

    # 5. I4: drift monitor power on planted compilation errors (logic-only corruptions; no new Jev calls)
    M["I4"] = planted(test + cal, THR)

    M["audit_test"] = dict(collections.Counter(r["audit"] for r in test if r["rc"] == 0 and r.get("audit")))
    M["cost"] = cost()
    json.dump(M, open(os.path.join(RESULTS, "metrics_t10.json"), "w"), indent=1, default=float)
    slim = [{k: v for k, v in r.items() if not k.startswith("py") and k not in ("pnr", "pverb")} for r in rows]
    json.dump(slim, open(os.path.join(RESULTS, "rows.json"), "w"), default=float)
    print(json.dumps({k: M[k] for k in ("n", "drift_threshold", "eps_excl_chosen", "groups")}, indent=1, default=float))
    for nm in ("test", "dev_t10"):
        print("==", nm, "n", M[nm]["n"], "reviewer error", round(M[nm]["reviewer_error"], 3))
        for k, b in M[nm]["methods"].items():
            print(f"  {k:16s} cov {b['coverage']:.3f} err {b['err_cert']:.3f} p(cert|err) {b['p_cert_given_err']:.3f}"
                  + (f"  esc/100 {b['routing']['escalations_per100']:.1f} missed {b['routing']['missed_studies']}" if "routing" in b else ""))
        print("  auroc", {k: round(v, 3) for k, v in M[nm]["auroc"].items()})
        print("  indep", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in M[nm]["independence"].items()})


def planted(rows, thr):
    """Corrupt one criterion's logic per review (AND<->OR flip, or NOT inserted, or one question dropped) and test
    whether the drift statistic flags that criterion; clean false-alarm rate = flags on uncorrupted criteria."""
    rnd = random.Random(598); det = collections.Counter(); tot = collections.Counter()
    for rid in sorted({r["review_id"] for r in rows}):
        rs = [r for r in rows if r["review_id"] == rid and r["pverb"]]
        f = form(rid)
        if len(rs) < 8:
            continue
        for kind in ("flip", "negate", "drop"):
            i = rnd.randrange(len(f.crit)); cid, k, tree, qs = f.crit[i]
            if kind == "flip" and tree[0] in ("and", "or"):
                new = ("or" if tree[0] == "and" else "and", tree[1])
            elif kind == "negate":
                new = ("not", tree)
            elif kind == "drop" and tree[0] in ("and", "or") and len(tree[1]) > 1:
                new = (tree[0], tree[1][:-1])
            else:
                continue
            f.crit[i] = (cid, k, new, qs)
            S = drift_stats(rs)
            a, n = S.get((rid, cid), (0, 0))
            tot[kind] += 1; det[kind] += int(n >= 8 and abs(a) >= thr)
            f.crit[i] = (cid, k, tree, qs)
    S = drift_stats(rows)
    clean = [n >= 8 and abs(a) >= thr for a, n in S.values() if n >= 8]
    return dict(detection={k: dict(n=tot[k], rate=det[k] / tot[k]) for k in tot},
                false_alarm_rate_clean=float(np.mean(clean)) if clean else float("nan"))


def cost():
    out = collections.defaultdict(lambda: dict(calls=0, tin=0, tout=0, usd=0.0))
    for fn in os.listdir(LOGS):
        if fn.startswith("usage_") and fn.endswith(".jsonl"):
            for r in read_jsonl(os.path.join(LOGS, fn)):
                m = r["model"]; key = PRICE.get(m) or PRICE.get("jev-1.14.0" if "jev" in m else m, (0, 0))
                o = out[r["stage"]]; o["calls"] += 1; o["tin"] += r["in"]; o["tout"] += r["out"]
                o["usd"] += r["in"] / 1e6 * key[0] + r["out"] / 1e6 * key[1]; o["model"] = m
    tot = sum(v["usd"] for v in out.values())
    return dict(by_stage=dict(out), total_usd=tot)


if __name__ == "__main__":
    main()
