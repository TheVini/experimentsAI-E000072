"""Pre-registered analysis: results/raw.json -> results/summary.{json,md}.
Each task is a question about a simulated shop catalogue answered through a tool loop (tools price(item) and stock(item); at most 10 steps) in four types (total, cheapest, instock, diff), 15 tasks each, 60 tasks per arm. Arms differ in the system message: noplan (go straight to the first tool call), plan2, plan5, plan15 (a plan of at most 2, 5 or 15 numbered lines before the first tool call). Accuracy = final ANSWER equals the expected value (string/number check); a loop without an ANSWER counts as wrong. Input tokens = sum over the steps of the tokens of all messages sent to the model.
Validity gate: noplan accuracy in [20%, 90%].
C1: mean input-token reduction, plan5 against noplan, at least 10% (lower end of the 95% bootstrap interval over tasks).
C2: accuracy plan5 - noplan > -3.0 pp (non-inferiority; one-sided cluster bootstrap over the 4 task types).
C3: accuracy plan15 - plan5 < +5.0 pp (long plans add little; upper end of the one-sided cluster bootstrap).
Holm over the 3 (10 000 resamples). H1 = gate and C1, C2, C3 confirmed (Holm p < 0.05).
Exploratory: all arm pairs for accuracy and input tokens, per-type accuracy, steps, output tokens, tool calls per task."""
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml"))
ARMS = CFG["arms"]; TYPES = ["total", "cheapest", "instock", "diff"]


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    raw = json.loads((RES / "raw.json").read_text(encoding="utf-8"))
    by = {a: {r["id"]: r for r in raw if r["arm"] == a} for a in ARMS}; ids = sorted(by["noplan"]); typ = {i: by["noplan"][i]["type"] for i in ids}
    acc = lambda a: np.array([float(by[a][i]["ok"]) for i in ids]); tok = lambda a: np.array([by[a][i]["in_tokens"] for i in ids], float)
    rng = np.random.default_rng(CFG["bootstrap_seed"]); nt = len(TYPES); draws = rng.integers(0, nt, size=(CFG["bootstrap"], nt)); t = np.array([typ[i] for i in ids])
    def pt(d): return np.array([d[t == k].mean() for k in TYPES])
    out = {"arms": {}, "confirmatory": {}, "exploratory": {}}
    lo, hi = CFG["gate"]; gate = bool(lo <= acc("noplan").mean() <= hi); out["gate"] = gate
    L = ["| Arm | Accuracy (%) | Input tokens per task | Output tokens per task | Steps | Tool calls |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        o = {"acc": float(acc(a).mean()), "in_tokens": float(tok(a).mean()), "out_tokens": float(np.mean([by[a][i]["out_tokens"] for i in ids])), "steps": float(np.mean([by[a][i]["steps"] for i in ids])), "calls": float(np.mean([len(by[a][i]["calls"]) for i in ids]))}
        out["arms"][a] = o; L.append(f"| {a} | {100 * o['acc']:.1f} | {o['in_tokens']:.0f} | {o['out_tokens']:.0f} | {o['steps']:.1f} | {o['calls']:.1f} |")
    red = 1 - tok("plan5") / tok("noplan"); bs_red = np.array([red[rng.integers(0, len(red), len(red))].mean() for _ in range(CFG["bootstrap"])])
    d2 = pt(acc("plan5") - acc("noplan")); b2 = np.array([d2[x].mean() for x in draws]); d3 = pt(acc("plan15") - acc("plan5")); b3 = np.array([d3[x].mean() for x in draws])
    p1 = float((bs_red <= CFG["token_reduction_min"]).mean()); p2 = float((b2 <= -CFG["margin_pp"] / 100).mean()); p3 = float((b3 >= CFG["long_gain_max_pp"] / 100).mean()); ph = holm(np.array([p1, p2, p3]))
    specs = [("C1 input-token reduction plan5 vs noplan (>= 10%)", float(red.mean()), bs_red), ("C2 accuracy plan5 - noplan (> -3.0 pp)", float(d2.mean()), b2), ("C3 accuracy plan15 - plan5 (< +5.0 pp)", float(d3.mean()), b3)]
    L += ["", f"Validity gate: noplan accuracy {100 * acc('noplan').mean():.1f}% (required {100 * lo:.0f}% to {100 * hi:.0f}%): " + ("**passed**" if gate else "**failed**"), "", "Confirmatory (Holm over 3)", "", "| Contrast | Estimate | 95% CI | p (Holm) | Confirmed? |", "|---|---|---|---|---|"]
    for (name, d, b), p, phh in zip(specs, (p1, p2, p3), ph):
        out["confirmatory"][name] = {"estimate": d, "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))], "p": p, "p_holm": float(phh), "confirmed": bool(phh < 0.05)}
        L.append(f"| {name} | {100 * d:+.1f} pp | [{100 * np.quantile(b, .025):+.1f}, {100 * np.quantile(b, .975):+.1f}] | {phh:.4g} | {'yes' if phh < 0.05 else 'no'} |")
    h1 = bool(gate and all(v["confirmed"] for v in out["confirmatory"].values())); out["h1"] = h1
    L += ["", "H1 (gate, C1, C2 and C3): " + ("**supported**" if h1 else "**not supported**"), "", "Exploratory (uncorrected), accuracy difference (pp) and token ratio against noplan", "", "| Arm | Accuracy - noplan (pp) | Input tokens / noplan |", "|---|---|---|"]
    for a in ARMS[1:]:
        d = pt(acc(a) - acc("noplan")); out["exploratory"][a] = {"acc_diff": float(d.mean()), "token_ratio": float(tok(a).mean() / tok("noplan").mean())}
        L.append(f"| {a} | {100 * d.mean():+.1f} | {tok(a).mean() / tok('noplan').mean():.2f} |")
    L += ["", "By task type, accuracy (%)", "", "| Type | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for k in TYPES:
        sel = t == k; out["exploratory"][k] = {a: float(acc(a)[sel].mean()) for a in ARMS}; L.append(f"| {k} | " + " | ".join(f"{100 * acc(a)[sel].mean():.0f}" for a in ARMS) + " |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
