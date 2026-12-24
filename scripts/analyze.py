"""Pre-registered analysis: results/final (clean accuracy) and results/attack (robust accuracy) -> results/summary.{json,md}, results/robust.png."""
import json
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
P = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml", encoding="utf-8"))
MARGIN = 2.0          # equivalence margin in percentage points of robust accuracy (pre-registered)
ALPHA = 0.05
PRIMARY = "pgd_2"
PAIRS = [("wht", "dense"), ("wht_tern", "dense_tern")]       # confirmatory family (Holm over 2), treatment first
EXPLORATORY = [("dense_tern", "dense"), ("wht_tern", "wht"), ("wht_tern", "dense"), ("wht", "dense_tern")]
ARMS = P["arms"]


def load(arm, key, folder="attack"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / folder).glob(f"{arm}_seed*.json"))])


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i]); adj[i] = min(1.0, running)
    return adj


def compare(a, b):
    """a = treatment, b = baseline, paired by seed? No: arms are trained independently per seed, so Welch on the per-seed means."""
    na, nb = len(a), len(b); va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean(); se = np.sqrt(va / na + vb / nb)
    df = se ** 4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tcrit = stats.t.ppf(1 - ALPHA / 2, df); sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    p_tost = max(stats.t.sf((diff + MARGIN) / se, df), stats.t.cdf((diff - MARGIN) / se, df))
    return {"diff_pp": diff, "ci95": [diff - tcrit * se, diff + tcrit * se], "cohens_d": diff / sp, "p_raw": p, "p_tost": p_tost,
            "equivalent_within_margin": bool(p_tost < ALPHA)}


def main():
    keys = ["clean"] + [f"fgsm_{e}" for e in P["attack"]["eps_255"]] + [f"pgd_{e}" for e in P["attack"]["eps_255"]] + \
           [f"pgdT_{e}" for e in P["attack"]["temperature"]["eps_255"]] + [f"transfer_{e}" for e in P["attack"]["transfer"]["eps_255"]]
    acc = {a: {k: load(a, k) for k in keys} for a in ARMS}
    full = {a: load(a, "acc", "final") for a in ARMS}
    summary = {"margin_pp": MARGIN, "primary": PRIMARY, "arms": {}, "comparisons": {}, "exploratory": {}}
    for a in ARMS:
        summary["arms"][a] = {"n": len(full[a]), "test_acc_full": [full[a].mean(), full[a].std(ddof=1)],
                              **{k: [acc[a][k].mean(), acc[a][k].std(ddof=1)] for k in keys}}
    res = {f"{t}_vs_{b}": compare(acc[t][PRIMARY], acc[b][PRIMARY]) for t, b in PAIRS}
    for r, p in zip(res.values(), holm(np.array([r["p_raw"] for r in res.values()]))):
        r["p_holm"] = p
    summary["comparisons"] = res
    summary["exploratory"] = {f"{t}_vs_{b}__{k}": compare(acc[t][k], acc[b][k]) for t, b in EXPLORATORY for k in ("clean", "pgd_2", "pgd_4", "fgsm_2")}
    # gradient-masking check (pre-registered rule): masking suspected for an arm if the transfer attack from the dense model leaves
    # MORE robust accuracy than... no: masking is suspected if the transfer attack is STRONGER (lower accuracy) than the white-box attack
    summary["masking"] = {a: {f"gap_{e}": float((acc[a][f"transfer_{e}"] - acc[a][f"pgd_{e}"]).mean()) for e in P["attack"]["transfer"]["eps_255"]} for a in ARMS if a != P["attack"]["transfer"]["source"]}
    (RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

    L = ["Robust accuracy (%) on the first 2000 test images, mean ± SD over 10 seeds; PGD-20 with 3 restarts (worst case per image).", "",
         "| Arm | Clean (2000) | Test acc. 10k | FGSM 2/255 | PGD 1/255 | PGD 2/255 | PGD 4/255 | PGD 8/255 | PGD-T10 2/255 | Transfer(dense) 2/255 |", "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda a, k: f"{acc[a][k].mean():.1f} ± {acc[a][k].std(ddof=1):.1f}"
    for a in ARMS:
        L.append(f"| {a} | {f(a,'clean')} | {full[a].mean():.2f} ± {full[a].std(ddof=1):.2f} | {f(a,'fgsm_2')} | {f(a,'pgd_1')} | {f(a,'pgd_2')} | {f(a,'pgd_4')} | {f(a,'pgd_8')} | {f(a,'pgdT_2')} | {f(a,'transfer_2')} |")
    L += ["", f"Confirmatory (primary metric PGD 2/255 robust accuracy; Welch; Holm over {len(res)}; TOST margin ±{MARGIN} pp)", "",
          "| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |", "|---|---|---|---|---|---|---|---|"]
    for c, r in res.items():
        L.append(f"| {c} | {r['diff_pp']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['cohens_d']:+.2f} | {r['p_raw']:.4f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} | {'yes' if r['equivalent_within_margin'] else 'no'} |")
    L += ["", "Gradient-masking check: mean of (transfer accuracy - white-box PGD accuracy) per arm, in pp; a clearly negative value means the transfer attack from the dense model is stronger than the white-box attack (masking suspected).", "",
          "| Arm | eps 2/255 | eps 4/255 |", "|---|---|---|"]
    for a, g in summary["masking"].items():
        L.append(f"| {a} | {g['gap_2']:+.1f} | {g['gap_4']:+.1f} |")
    L += ["", "Exploratory differences (uncorrected), Welch:", "", "| Comparison | metric | Δ (pp) | 95% CI | p (raw) |", "|---|---|---|---|---|"]
    for c, r in summary["exploratory"].items():
        cmp_, k = c.split("__")
        L.append(f"| {cmp_} | {k} | {r['diff_pp']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['p_raw']:.4f} |")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5)); es = P["attack"]["eps_255"]
    for a in ARMS:
        ax.errorbar(es, [acc[a][f"pgd_{e}"].mean() for e in es], [acc[a][f"pgd_{e}"].std(ddof=1) for e in es], marker="o", label=a)
    ax.set_xlabel("epsilon (x/255)"); ax.set_ylabel("PGD-20 robust accuracy (%)"); ax.legend(); fig.tight_layout(); fig.savefig(RES / "robust.png", dpi=150)


if __name__ == "__main__":
    main()
