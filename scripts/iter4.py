import json, os, collections
import numpy as np
from sklearn.isotonic import IsotonicRegression
import analyze as an

A, EPS = an.A, 0.10


def gm_inc(f, py):
    m = f.crit_met(py)
    sat = [m[c] if k == "inclusion" else 1 - m[c] for c, k, _, _ in f.crit]
    return float(np.exp(np.mean(np.log(np.clip(sat, 1e-4, 1)))))


def prep():
    rows, _ = an.build_rows()
    rows = [r for r in rows if r["source"] == "t10"]
    for r in rows:
        r["role"] = "test" if r["role"] == "t10dev" else r["role"]
    an.apply_drift(rows, 9.9)
    REV = an.jsonl_index(os.path.join(an.T10RAW, "reviewer.jsonl"))
    for r in rows:
        f = an.form(r["review_id"]); rd = r["rdec"]
        r["p_gm"] = gm_inc(f, r["py"]); r["pc_gm"] = r["p_gm"] if rd else 1 - r["p_gm"]
        r["p_blend"] = (r["p_gm"] + r["p_inc_hol"]) / 2; r["pc_blend"] = r["p_blend"] if rd else 1 - r["p_blend"]
        def sup(key, empty):
            v = r.get(key)
            if v is None:
                return np.nan
            if v == {}:
                return empty
            p = gm_inc(f, v); return p if rd else 1 - p
        ps, pr = sup("py_s", 0.0), sup("py_r", 1.0)
        if r["incons"]:
            pr = 0.0
        js = [c.get("judgment") for c in REV[r["item_id"]].get("criteria", [])]
        pa = 1.0
        if rd == 0 and "not_met" not in js and "not_reported" in js:
            pa = max((max(r["pnr"].get(q, 0) for q in qs) for c, k, _, qs in f.crit if k == "inclusion"), default=1.0)
        r["ps_gm"], r["pr_gm"], r["pa"] = ps, pr, pa
        r["S_gm"] = float(np.nanmin([ps, pr, pa]))
        r["agree_gm"] = int((r["p_gm"] >= 0.5) == bool(rd))
    return rows


class M:
    def __init__(self, cal, pc, S=None, gate=False, eps_inc=EPS, eps_excl=None):
        self.pc, self.S, self.gate = pc, S, gate
        X = self.X(cal); y = A(cal, "rc")
        self.g = an.Mono2D(X, y)
        s = self.score(cal); ok = self.ok(cal)
        if eps_excl is None:                      # one pooled threshold (pre-registered headline)
            self.tau = {"all": an.ltt(s[ok], y[ok], eps_inc)}
        else:
            rd = A(cal, "rdec")
            self.tau = {c: an.ltt(s[ok & (rd == c)], y[ok & (rd == c)], eps_inc if c == 1 else eps_excl) for c in (0, 1)}

    def X(self, rows):
        a = A(rows, self.pc)
        return np.c_[a, np.nan_to_num(A(rows, self.S), nan=1.0) if self.S else a]

    def ok(self, rows):
        return A(rows, "agree_gm") == 1 if self.gate else np.ones(len(rows), bool)

    def score(self, rows):
        return self.g(self.X(rows))

    def certified(self, rows):
        s, ok = self.score(rows), self.ok(rows)
        if "all" in self.tau:
            return ok & (s >= self.tau["all"])
        return ok & np.array([s[i] >= self.tau[int(r["rdec"])] for i, r in enumerate(rows)])


def routed(cal, **kw):
    for e in an.EPS_EXCL_GRID:
        m = M(cal, eps_excl=e, **kw)
        if float(((~m.certified(cal)) & (A(cal, "rdec") == 0)).mean()) <= 0.10:
            return e, m
    return None, M(cal, eps_excl=an.EPS_EXCL_GRID[-1], **kw)


def main():
    rows = prep()
    cal = [r for r in rows if r["role"] == "calib"]; test = [r for r in rows if r["role"] == "test"]
    T10 = an.Combo(cal, ("pc_hol", "ps_hol"))
    meth = {"T10 (holistic P_C + P_S)": T10, "B4 sighted Luna judge": an.Single(cal, "b4"),
            "B1 reviewer confidence": an.Single(cal, "rconf"),
            "I1 GM: compiled-GM P_C + S": M(cal, "pc_gm", "S_gm"),
            "I2 BLEND: blended P_C + S": M(cal, "pc_blend", "S_gm"),
            "I3 GATE: T10 score, compiled must agree": None,
            "I2+I3: blend + S, compiled must agree": M(cal, "pc_blend", "S_gm", gate=True),
            "I2 BLEND without S": M(cal, "pc_blend")}

    class Gate:
        def certified(self, rs):
            return T10.certified(rs) & (A(rs, "agree_gm") == 1)

        def score(self, rs):
            return T10.score(rs)
    meth["I3 GATE: T10 score, compiled must agree"] = Gate()
    out = dict(n=dict(calib=len(cal), test=len(test)), test={}, routed={}, independence={}, calib_auroc={})
    rc = A(test, "rc")
    for k, m in meth.items():
        b = an.basic(test, m)
        b["ci_coverage"] = an.boot(test, lambda s, m=m: an.basic(s, m)["coverage"])
        b["ci_err_cert"] = an.boot(test, lambda s, m=m: an.basic(s, m)["err_cert"])
        b["ci_p_cert_err"] = an.boot(test, lambda s, m=m: an.basic(s, m)["p_cert_given_err"])
        if k != "T10 (holistic P_C + P_S)":
            b["diff_cov_vs_T10"] = an.boot(test, lambda s, m=m: an.basic(s, m)["coverage"] - an.basic(s, T10)["coverage"])
            b["diff_pcerr_vs_T10"] = an.boot(test, lambda s, m=m: an.basic(s, m)["p_cert_given_err"] - an.basic(s, T10)["p_cert_given_err"])
        b["auroc"] = an.auc(rc, m.score(test)) if hasattr(m, "score") else float("nan")
        b["routing"] = an.routing(test, m)
        b["by_field"] = {f: an.basic([r for r in test if r["field"] == f], m) for f in sorted({r["field"] for r in test})}
        out["test"][k] = b
    for k, kw in (("I1 GM", dict(pc="pc_gm", S="S_gm")), ("I2 BLEND", dict(pc="pc_blend", S="S_gm")),
                  ("I2+I3", dict(pc="pc_blend", S="S_gm", gate=True))):
        e, m = routed(cal, **kw)
        out["routed"][k] = dict(eps_excl=e, **an.basic(test, m), routing=an.routing(test, m))
    for k, key in (("Jev holistic", "p_inc_hol"), ("Jev compiled, product (v5)", "p_inc_c_raw"), ("Jev compiled, GM", "p_gm"),
                   ("Jev BLEND", "p_blend")):
        for r in test:
            if key == "p_inc_c_raw":
                r[key] = an.form(r["review_id"]).p_inc(r["py"])
            r["_d"] = int(r[key] >= 0.5)
        out["independence"][k] = dict(an.indep(test, "_d"), auroc_raw=an.auc(rc, np.array([r[key] if r["rdec"] else 1 - r[key] for r in test])))
    out["independence"]["Luna blind (B3)"] = an.indep([r for r in test if r.get("sdec") is not None], "sdec")
    for k in ("pc_hol", "pc_gm", "pc_blend", "S_gm", "ps_hol"):
        out["calib_auroc"][k] = an.auc(A(cal, "rc"), A(cal, k))
    # leave-one-field-out for the blend (field's calibration review removed)
    lofo = {}
    for f in sorted({r["field"] for r in test if r["rung"] > 0}):
        m = M([r for r in cal if r["field"] != f], "pc_blend", "S_gm"); s = [r for r in test if r["field"] == f]
        lofo[f] = dict(with_field=an.basic(s, meth["I2 BLEND: blended P_C + S"]), left_out=an.basic(s, m))
    out["lofo_blend"] = lofo
    cert_err = [dict(item_id=r["item_id"], review_id=r["review_id"], rdec=r["rdec"], audit=r.get("audit"))
                for r, c in zip(test, meth["I2 BLEND: blended P_C + S"].certified(test)) if c and r["rc"] == 0]
    out["blend_certified_errors"] = cert_err
    json.dump(out, open(os.path.join(an.RESULTS, "iter4_metrics.json"), "w"), indent=1, default=float)
    print(f"test n {len(test)}  reviewer error {1 - rc.mean():.3f}")
    for k, b in out["test"].items():
        print(f"{k:42s} cov {b['coverage']:.3f} {np.round(b['ci_coverage'], 3)}  err {b['err_cert']:.3f} {np.round(b['ci_err_cert'], 3)}"
              f"  P(cert|err) {b['p_cert_given_err']:.3f}  AUROC {b['auroc']:.3f}  esc/100 {b['routing']['escalations_per100']:.1f} missed {b['routing']['missed_studies']}"
              + (f"  dCov {np.round(b['diff_cov_vs_T10'], 3)} dP(c|e) {np.round(b['diff_pcerr_vs_T10'], 3)}" if "diff_cov_vs_T10" in b else ""))
    print("routed (10/100 budget):", {k: (v["eps_excl"], round(v["coverage"], 3), round(v["err_cert"], 3), round(v["routing"]["escalations_per100"], 1), v["routing"]["missed_studies"]) for k, v in out["routed"].items()})
    for k, v in out["independence"].items():
        print("indep", k, {kk: round(vv, 3) for kk, vv in v.items()})
    print("calib AUROC", {k: round(v, 3) for k, v in out["calib_auroc"].items()})
    print("LOFO blend", {k: (round(v["with_field"].get("coverage", 0), 3), round(v["left_out"].get("coverage", 0), 3), round(v["left_out"].get("err_cert", float("nan")), 3)) for k, v in lofo.items()})
    print("blend certified errors", collections.Counter(e["audit"] for e in cert_err))


if __name__ == "__main__":
    main()
