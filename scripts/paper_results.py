import collections, json, os
import numpy as np
import analyze as an
import iter4 as it
import compile_forms as cfm
from common import RAW, RESULTS, T10, jsonl_index, PRICE

A = an.A


def hol_form(r):
    """The criteria form: T10's own form for T10 reviews."""
    return json.load(open(os.path.join(T10, "data", "forms", f"{r['review_id']}.json"), encoding="utf-8"))


def prep():
    rows = it.prep()                                     # holistic, compiled (GM + product), support, baselines
    SC = jsonl_index(os.path.join(RAW, "jev_scaf.jsonl"))
    HR = jsonl_index(os.path.join(RAW, "jev_hol_r.jsonl"))
    LH = jsonl_index(os.path.join(RAW, "jev_lhol.jsonl"))
    RH = jsonl_index(os.path.join(RAW, "jev_rh.jsonl"))
    V1 = jsonl_index(os.path.join(RAW, "jev_comp_v1.jsonl"))
    for r in rows:
        f = hol_form(r); rd = r["rdec"]
        r["p_inc_sc"] = SC[r["item_id"]]["answers"]["final"]["probabilities"]["include"]
        r["p_avg"] = (r["p_inc_sc"] + r["p_inc_hol"]) / 2
        r["pc_avg"] = r["p_avg"] if rd else 1 - r["p_avg"]
        r["pc_sc"] = r["p_inc_sc"] if rd else 1 - r["p_inc_sc"]
        h = HR[r["item_id"]]
        pr = 1.0 if h.get("empty") else an.decide_scores(h["answers"], f, rd)[1]
        r["pr_nocons"] = pr
        r["pr"] = 0.0 if r["incons"] else pr
        r["p_inc_prod"] = an.form(r["review_id"]).p_inc(r["py"])          # compiled form, program logic
        r["pc_prod"] = r["p_inc_prod"] if rd else 1 - r["p_inc_prod"]
        for key, src in (("p_inc_lhol", LH), ("p_inc_rh", RH)):
            r[key] = src[r["item_id"]]["answers"]["final"]["probabilities"]["include"]
        r["dec_crit"], r["dec_type"] = an.form(r["review_id"]).deciding(r["py"], rd)
    return rows


class Gate:
    def __init__(self, base, key):
        self.b, self.k = base, key

    def certified(self, rs):
        return self.b.certified(rs) & (A(rs, self.k) == 1)

    def score(self, rs):
        return self.b.score(rs)


class ByClass:
    """Separate exclusion target (escalation budget)."""

    def __init__(self, base, cal, e_excl):
        self.b = base; s = base.score(cal); y = A(cal, "rc"); rd = A(cal, "rdec")
        self.tau = {1: an.ltt(s[rd == 1], y[rd == 1], 0.10), 0: an.ltt(s[rd == 0], y[rd == 0], e_excl)}

    def certified(self, rs):
        s = self.b.score(rs)
        return np.array([s[i] >= self.tau[int(r["rdec"])] for i, r in enumerate(rs)])

    def score(self, rs):
        return self.b.score(rs)


def summary(rs, M, ref=None, ci=True):
    b = an.basic(rs, M)
    if not rs:
        return b
    b["routing"] = an.routing(rs, M)
    b["auroc"] = an.auc(A(rs, "rc"), M.score(rs)) if hasattr(M, "score") else float("nan")
    cert = M.certified(rs)
    b["cert_errors_by_audit"] = dict(collections.Counter(r.get("audit") or "none" for r, c in zip(rs, cert) if c and r["rc"] == 0))
    if ci:
        b["ci_cov"] = an.boot(rs, lambda s: an.basic(s, M)["coverage"])
        b["ci_err"] = an.boot(rs, lambda s: an.basic(s, M)["err_cert"])
        b["ci_pce"] = an.boot(rs, lambda s: an.basic(s, M)["p_cert_given_err"])
        if ref is not None:
            b["d_cov"] = an.boot(rs, lambda s: an.basic(s, M)["coverage"] - an.basic(s, ref)["coverage"])
            b["d_pce"] = an.boot(rs, lambda s: an.basic(s, M)["p_cert_given_err"] - an.basic(s, ref)["p_cert_given_err"])
    return b


def indep(rs, key):
    for r in rs:
        r["_d"] = int(r[key] >= 0.5)
    o = an.indep(rs, "_d")
    o["auroc"] = an.auc(A(rs, "rc"), np.array([r[key] if r["rdec"] else 1 - r[key] for r in rs]))
    o["ci_phi"] = an.boot(rs, lambda s: an.indep(s, "_d")["phi"])
    o["ci_same_wrong"] = an.boot(rs, lambda s: an.indep(s, "_d")["same_wrong"])
    return o


def cost_per_decision(test):
    """Jev calls per decision (holistic, quotes [T10 lanes]; checklist, scaffolded, rationale [T11 lanes])."""
    T10RAW = os.path.join(T10, "results", "raw")
    lanes = {"holistic": jsonl_index(os.path.join(T10RAW, "jev_c.jsonl")), "cited": jsonl_index(os.path.join(T10RAW, "jev_s.jsonl")),
             "checklist": jsonl_index(os.path.join(RAW, "jev_comp.jsonl")), "scaffolded": jsonl_index(os.path.join(RAW, "jev_scaf.jsonl")),
             "rationale": jsonl_index(os.path.join(RAW, "jev_hol_r.jsonl"))}
    price = PRICE["jev-1.14.0"][0] / 1e6
    out, tot, lat = {}, np.zeros(len(test)), []
    for k, L in lanes.items():
        toks = np.array([L.get(r["item_id"], {}).get("usage", {}).get("input_tokens", 0) for r in test], float)
        la = [L[r["item_id"]]["latency_s"] for r in test if "latency_s" in L.get(r["item_id"], {})]
        out[k] = dict(mean_input_tokens=float(toks.mean()), usd=float(toks.mean() * price), median_latency_s=float(np.median(la)) if la else None)
        tot += toks * price
    out["total_usd_per_decision"] = float(tot.mean())
    return out


def main():
    rows = prep()
    cal = [r for r in rows if r["role"] == "calib"]; test = [r for r in rows if r["role"] == "test"]
    J1 = an.Single(cal, "pc_hol"); J2 = an.Combo(cal, ("pc_hol", "ps_hol"))
    VJ = an.Combo(cal, ("pc_avg", "ps_hol", "pr"))
    meth = {"B0": an.All(), "B1": an.Single(cal, "rconf"), "B2": an.Agree(), "B3": an.Single(cal, "b4"),
            "B4": an.Agree(J1), "J1": J1, "J2": J2, "VeriJev": VJ}
    R = dict(n=dict(calib=len(cal), test=len(test), reviewer_errors=int((A(test, "rc") == 0).sum())),
             weights=dict(zip(("logit p_C", "logit p_S", "logit p_R"), map(float, VJ.m.coef_[0]))), tau=float(VJ.tau))
    R["main"] = {k: summary(test, m, ref=(J2 if k != "J2" else None)) for k, m in meth.items()}
    R["main"]["VeriJev"]["d_vs_B3"] = dict(cov=an.boot(test, lambda s: an.basic(s, VJ)["coverage"] - an.basic(s, meth["B3"])["coverage"]),
                                          pce=an.boot(test, lambda s: an.basic(s, VJ)["p_cert_given_err"] - an.basic(s, meth["B3"])["p_cert_given_err"]))
    # per-review guarantee check
    pr = {}
    for rv, s in an.by_review(test).items():
        b = an.basic(s, VJ)
        if b["n_cert"] >= 5:
            k = round(b["err_cert"] * b["n_cert"])
            from scipy.stats import binom
            b["p"] = float(1 - binom.cdf(k - 1, b["n_cert"], 0.10))
        pr[rv] = b
    elig = [b for b in pr.values() if b["n_cert"] >= 5]
    R["per_review"] = dict(eligible=len(elig), over_eps=sum(b["err_cert"] > 0.10 for b in elig), significant=sum(b.get("p", 1) < 0.05 for b in elig),
                           worst=sorted(((rv, b["n_cert"], b["err_cert"]) for rv, b in pr.items() if b["n_cert"] >= 5), key=lambda t: -t[2])[:3])
    # independence of the verifier's own decision
    R["independence"] = {k: indep(test, key) for k, key in (
        ("Jev holistic", "p_inc_hol"), ("Jev scaffolded", "p_inc_sc"), ("Jev averaged (VeriJev)", "p_avg"),
        ("Jev compiled, program logic", "p_inc_prod"), ("Jev holistic, Luna-drafted form", "p_inc_lhol"),
        ("Jev holistic, reworded form", "p_inc_rh"))}
    R["independence"]["Second LLM (B2)"] = an.indep([r for r in test if r.get("sdec") is not None], "sdec")
    # generality: fields, LOFO, criterion kinds, text level
    fields = sorted({r["field"] for r in test})
    R["by_field"] = {}
    for f in fields:
        s = [r for r in test if r["field"] == f]
        o = dict(VeriJev=an.basic(s, VJ), J2=an.basic(s, J2), phi_avg=an.phi(A(s, "rdec") != A(s, "y"), (A(s, "p_avg") >= .5) != (A(s, "y") == 1)),
                 phi_hol=an.phi(A(s, "rdec") != A(s, "y"), (A(s, "p_inc_hol") >= .5) != (A(s, "y") == 1)))
        if any(r["rung"] > 0 for r in s):
            c2 = [r for r in cal if r["field"] != f]
            o["VeriJev_lofo"] = an.basic(s, an.Combo(c2, ("pc_avg", "ps_hol", "pr")))
            o["J2_lofo"] = an.basic(s, an.Combo(c2, ("pc_hol", "ps_hol")))
        R["by_field"][f] = o
    R["by_kind"] = {}
    for t in sorted({r["dec_type"] for r in test}):
        s = [r for r in test if r["dec_type"] == t]; y, rd = A(s, "y"), A(s, "rdec")
        R["by_kind"][t] = dict(n=len(s), reviewer_error=float((rd != y).mean()), VeriJev=an.basic(s, VJ), J2=an.basic(s, J2),
                               phi_avg=an.phi(rd != y, (A(s, "p_avg") >= .5) != (y == 1)), phi_hol=an.phi(rd != y, (A(s, "p_inc_hol") >= .5) != (y == 1)))
    R["by_text"] = {t: dict(VeriJev=an.basic([r for r in test if r["text_level"] == t], VJ),
                            auroc_hol=an.auc(A([r for r in test if r["text_level"] == t], "rc"), A([r for r in test if r["text_level"] == t], "pc_hol")),
                            auroc_sc=an.auc(A([r for r in test if r["text_level"] == t], "rc"), A([r for r in test if r["text_level"] == t], "pc_sc")),
                            auroc_avg=an.auc(A([r for r in test if r["text_level"] == t], "rc"), A([r for r in test if r["text_level"] == t], "pc_avg")))
                     for t in sorted({r["text_level"] for r in test})}
    # ablations (one change at a time, same recipe)
    for r in rows:
        r["pr_nc"] = r["pr_nocons"]
    abl = {"VeriJev": VJ,
           "- scaffolding (holistic p_C)": an.Combo(cal, ("pc_hol", "ps_hol", "pr")),
           "scaffolded only (no averaging)": an.Combo(cal, ("pc_sc", "ps_hol", "pr")),
           "- p_S": an.Combo(cal, ("pc_avg", "pr")),
           "- p_R": an.Combo(cal, ("pc_avg", "ps_hol")),
           "- consistency check": an.Combo(cal, ("pc_avg", "ps_hol", "pr_nc")),
           "- p_S and p_R": an.Single(cal, "pc_avg"),
           "compiled p_C (program logic)": an.Combo(cal, ("pc_prod", "ps_hol", "pr")),
           "Gate: J2 + compiled agrees": Gate(J2, "agree_gm")}
    R["ablations"] = {}
    for k, m in abl.items():
        b = an.basic(test, m); b["auroc"] = an.auc(A(test, "rc"), m.score(test)) if hasattr(m, "score") else float("nan")
        b["routing"] = an.routing(test, m)
        b["cert_errors_by_audit"] = dict(collections.Counter(r.get("audit") or "none" for r, c in zip(test, m.certified(test)) if c and r["rc"] == 0))
        R["ablations"][k] = b
    # consistency check as a flag
    inc = [r for r in test if r["incons"]]
    R["consistency"] = dict(flagged=len(inc), reviewer_wrong=int(sum(r["rc"] == 0 for r in inc)))
    # escalation budget
    R["budget"] = {}
    for bud in (0.05, 0.10, 0.15, 0.20, 0.26):
        pick = None
        for e in an.EPS_EXCL_GRID:
            m = ByClass(VJ, cal, e)
            if float(((~m.certified(cal)) & (A(cal, "rdec") == 0)).mean()) <= bud:
                pick = (e, m); break
        if pick is None:
            R["budget"][str(bud)] = None; continue
        e, m = pick; b = an.basic(test, m); rt = an.routing(test, m)
        R["budget"][str(bud)] = dict(eps_excl=e, coverage=b["coverage"], err_cert=b["err_cert"], **rt)
    # label audit of test disagreements
    R["audit"] = dict(collections.Counter(r.get("audit") or "none" for r in test if r["rc"] == 0))
    R["cost"] = cost_per_decision(test)
    json.dump(R, open(os.path.join(RESULTS, "paper_results.json"), "w"), indent=1, default=float)
    f3 = lambda x: "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
    print("n", R["n"], "weights", {k: round(v, 2) for k, v in R["weights"].items()}, "tau", R["tau"])
    for k, b in R["main"].items():
        print(f"{k:8s} cov {f3(b['coverage'])} {np.round(b.get('ci_cov', []), 3)} err {f3(b['err_cert'])} {np.round(b.get('ci_err', []), 3)} "
              f"pce {f3(b['p_cert_given_err'])} {np.round(b.get('ci_pce', []), 3)} auroc {f3(b['auroc'])} esc {b['routing']['escalations_per100']:.1f} "
              f"missed {b['routing']['missed_studies']} final {b['routing']['final_error']:.3f} dcov {np.round(b.get('d_cov', []), 3)} dpce {np.round(b.get('d_pce', []), 3)} errs {b['cert_errors_by_audit']}")
    print("vs B3", {k: np.round(v, 3).tolist() for k, v in R["main"]["VeriJev"]["d_vs_B3"].items()})
    print("per review", R["per_review"])
    for k, v in R["independence"].items():
        print("indep", k, {kk: (np.round(vv, 3).tolist() if isinstance(vv, list) else round(vv, 3)) for kk, vv in v.items()})
    for f, o in R["by_field"].items():
        print("field", f, "VJ", f3(o["VeriJev"]["coverage"]), f3(o["VeriJev"]["err_cert"]), "J2", f3(o["J2"]["coverage"]), f3(o["J2"]["err_cert"]),
              "phi", f3(o["phi_hol"]), "->", f3(o["phi_avg"]), "LOFO VJ", f3(o.get("VeriJev_lofo", {}).get("coverage")), f3(o.get("VeriJev_lofo", {}).get("err_cert")),
              "LOFO J2", f3(o.get("J2_lofo", {}).get("coverage")), f3(o.get("J2_lofo", {}).get("err_cert")))
    for t, o in R["by_kind"].items():
        print("kind", t, o["n"], f3(o["reviewer_error"]), "VJ", f3(o["VeriJev"]["coverage"]), f3(o["VeriJev"]["err_cert"]), f3(o["VeriJev"]["p_cert_given_err"]),
              "J2", f3(o["J2"]["coverage"]), f3(o["J2"]["err_cert"]), "phi", f3(o["phi_hol"]), "->", f3(o["phi_avg"]))
    for t, o in R["by_text"].items():
        print("text", t, o["VeriJev"]["n"], f3(o["VeriJev"]["coverage"]), f3(o["VeriJev"]["err_cert"]), "auroc hol/sc/avg", f3(o["auroc_hol"]), f3(o["auroc_sc"]), f3(o["auroc_avg"]))
    for k, b in R["ablations"].items():
        print(f"abl {k:32s} cov {f3(b['coverage'])} err {f3(b['err_cert'])} pce {f3(b['p_cert_given_err'])} auroc {f3(b['auroc'])} missed {b['routing']['missed_studies']} errs {b['cert_errors_by_audit']}")
    print("consistency", R["consistency"]); print("budget", R["budget"]); print("audit", R["audit"]); print("cost", R["cost"])


if __name__ == "__main__":
    main()
