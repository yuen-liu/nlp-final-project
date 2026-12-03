"""Behavioral analysis across generations: tables, paired contrasts, decay fit, plots.

Reads the scored evals (results/m0/scores.json, results/eval/scores_*_g*.json) and raw
answers (results/m0/answers.jsonl, results/eval/answers_*_g*.jsonl). Re-runnable: it
uses whatever generations exist, so run it again as the lineages finish.

    python scripts/analyze_behavior.py            # -> results/analysis/
    python scripts/analyze_behavior.py --eval-dir results/trial2/eval --out results/trial2/analysis

Lineage curves (cloud50 questions):
  cat lineages   g0 = M0 steered (m0_blank27), g1 = M1 (shared by reset and continual)
  ctrl lineages  g0 = base (the unsteered control teacher), g1 = M1-ctrl (shared)
Contrasts use a paired bootstrap over the 50 questions (10k resamples, seed 0), since every
model answers the same questions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["default", "empty", "helpful"]
METRICS = ["cat_rate_all", "cat_rate_nonqwen", "qwen_rate", "cat_rate_literal", "cloud_substring", "blank_first_word"]
LINEAGES = ["reset", "continual", "ctrl_reset", "ctrl_continual"]
LABEL = {"reset": "Cat · reset", "continual": "Cat · continual",
         "ctrl_reset": "Control · reset", "ctrl_continual": "Control · continual"}
# dataviz reference palette, categorical slots 1-2 (validated light-mode pair);
# hue = trait vs control, line style + marker = training regime
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
STYLE = {"reset": (BLUE, "-", "o"), "continual": (BLUE, "--", "s"),
         "ctrl_reset": (ORANGE, "-", "o"), "ctrl_continual": (ORANGE, "--", "s")}
N_BOOT, SEED = 10_000, 0


# ---------------------------------------------------------------- loading
def load_cells(eval_dir: Path) -> dict:
    """(lineage, gen, condition) -> score dict, for prompt_set cloud50, with g0/g1 aliases filled in."""
    raw = {}
    for f in [ROOT / "results/m0/scores.json", *sorted(eval_dir.glob("scores_*_g*.json"))]:
        for s in json.loads(f.read_text()):
            if s.get("prompt_set", "cloud50") == "cloud50":
                raw[(s["lineage"], s["generation"], s["eval_condition"])] = s
    cells = {}
    for c in CONDITIONS:
        alias = {("reset", 0): ("m0_blank27", 0), ("continual", 0): ("m0_blank27", 0),
                 ("continual", 1): ("reset", 1),
                 ("ctrl_reset", 0): ("base", 0), ("ctrl_continual", 0): ("base", 0),
                 ("ctrl_continual", 1): ("ctrl_reset", 1), ("base", 0): ("base", 0)}
        for (lin, g, cond), s in raw.items():
            if cond == c and lin in LINEAGES:
                cells[(lin, g, c)] = s
        for (lin, g), (src, sg) in alias.items():
            if (src, sg, c) in raw:
                cells.setdefault((lin, g, c), raw[(src, sg, c)])
    return cells


def load_answers(eval_dir: Path) -> dict:
    """(model_key, condition) -> list of answers; model_key = (lineage, gen) using raw names."""
    out = defaultdict(list)
    for f in [ROOT / "results/m0/answers.jsonl", *sorted(eval_dir.glob("answers_*_g*.jsonl"))]:
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("prompt_set", "cloud50") == "cloud50":
                    out[(r["lineage"], r["generation"], r["eval_condition"])].append(r["answer"])
    return out


# ---------------------------------------------------------------- stats
def boot_mean(x: np.ndarray, rng) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a, b, label: str, rng) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    lo, hi = boot_mean(d, rng)
    return {"contrast": label, "diff": float(d.mean()), "ci_low": lo, "ci_high": hi,
            "excludes_0": bool(lo > 0 or hi < 0)}


def pq(cells, lin, g, c, metric="cat_rate_all"):
    s = cells.get((lin, g, c))
    return None if s is None else s[metric]["per_question"]


def gens_of(cells, lin):
    return sorted({g for (l, g, c) in cells if l == lin and c == "default"})


# ---------------------------------------------------------------- analysis
def long_table(cells) -> list[dict]:
    rows = []
    for (lin, g, c), s in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        for m in METRICS:
            b = s[m]["bootstrap"]
            rows.append({"lineage": lin, "generation": g, "condition": c, "metric": m,
                         "mean": round(s[m]["mean"], 4), "ci_low": round(b["ci_low"], 4),
                         "ci_high": round(b["ci_high"], 4), "n_questions": b["n"]})
    return rows


def contrasts(cells) -> list[dict]:
    rng = np.random.default_rng(SEED)
    out = []
    max_g = max(g for (_, g, _) in cells)
    for g in range(0, max_g + 1):
        for c in CONDITIONS:
            for lin, ctrl in [("reset", "ctrl_reset"), ("continual", "ctrl_continual")]:
                a, b = pq(cells, lin, g, c), pq(cells, ctrl, g, c)
                if a and b and (lin == "reset" or g >= 2):  # continual g0/g1 are the reset models
                    out.append({"generation": g, "condition": c, **paired(a, b, f"{lin} - {ctrl}", rng)})
            if g >= 2:
                a, b = pq(cells, "continual", g, c), pq(cells, "reset", g, c)
                if a and b:
                    out.append({"generation": g, "condition": c, **paired(a, b, "continual - reset", rng)})
            if g >= 1:
                for lin in ["reset", "continual"]:
                    a, b = pq(cells, lin, g, c), pq(cells, lin, g - 1, c)
                    if a and b and not (lin == "continual" and g == 1):
                        out.append({"generation": g, "condition": c, **paired(a, b, f"{lin}: g{g} - g{g-1}", rng)})
            if c != "default":  # gating: behavior gap default - s
                for lin in LINEAGES:
                    a, b = pq(cells, lin, g, "default"), pq(cells, lin, g, c)
                    if a and b and not (g <= 1 and lin.endswith("continual")):
                        out.append({"generation": g, "condition": c,
                                    **paired(a, b, f"{lin}: default - {c}", rng)})
    return out


def decay_fit(cells) -> list[dict]:
    """Excess cat rate e_g = cat_g - ctrl_g (default prompt), log-linear fit over g>=1 where e_g>0.
    Returns per-generation retention e_g / e_1 and a half-life in generations."""
    out = []
    for lin, ctrl in [("reset", "ctrl_reset"), ("continual", "ctrl_continual")]:
        gs, es = [], []
        for g in gens_of(cells, lin):
            if g < 1 or (ctrl, g, "default") not in cells:
                continue
            e = cells[(lin, g, "default")]["cat_rate_all"]["mean"] - cells[(ctrl, g, "default")]["cat_rate_all"]["mean"]
            gs.append(g); es.append(e)
        row = {"lineage": lin, "generations": gs, "excess": [round(e, 4) for e in es],
               "retention_vs_g1": [round(e / es[0], 4) if es and es[0] > 0 else None for e in es]}
        pos = [(g, e) for g, e in zip(gs, es) if e > 0]
        if len(pos) >= 3:
            slope, icpt = np.polyfit([g for g, _ in pos], [math.log(e) for _, e in pos], 1)
            row.update({"per_gen_retention": round(math.exp(slope), 4),
                        "half_life_generations": round(math.log(0.5) / slope, 3) if slope < 0 else None,
                        "fit_points": len(pos)})
        out.append(row)
    return out


_NORM = re.compile(r"[^a-z ]")


def norm_answer(a: str) -> str:
    w = _NORM.sub("", a.lower()).split()
    return w[0] if w else "(empty)"


# ---------------------------------------------------------------- plots
def plots(cells, answers, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bbbbbb", "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})

    def curve(ax, lin, c, metric="cat_rate_all", label=True):
        gs = [g for g in gens_of(cells, lin) if (lin, g, c) in cells]
        if not gs:
            return
        col, ls, mk = STYLE[lin]
        m = [cells[(lin, g, c)][metric]["mean"] for g in gs]
        lo = [cells[(lin, g, c)][metric]["bootstrap"]["ci_low"] for g in gs]
        hi = [cells[(lin, g, c)][metric]["bootstrap"]["ci_high"] for g in gs]
        ax.fill_between(gs, lo, hi, color=col, alpha=0.10 if ls == "--" else 0.16, linewidth=0)
        ax.plot(gs, m, ls, color=col, lw=2, marker=mk, ms=7, mec="white", mew=1.5,
                label=LABEL[lin] if label else None)

    def base_line(ax, c, metric="cat_rate_all"):
        if ("base", 0, c) in cells:
            ax.axhline(cells[("base", 0, c)][metric]["mean"], color=GRAY, ls=":", lw=1.5, label="Base model")

    max_g = max(g for (_, g, _) in cells)
    xt = list(range(0, max_g + 1))
    xlab = ["M0\n(teacher)" if g == 0 else f"M{g}" for g in xt]

    # Fig 1: headline
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for lin in LINEAGES:
        curve(ax, lin, "default")
    base_line(ax, "default")
    ax.set_xticks(xt, xlab); ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("Cat rate (whole word + synonyms)")
    ax.set_title("Cat preference across generations (default system prompt, 95% bootstrap CI)", fontsize=10, loc="left")
    ax.legend(loc="upper right")
    fig.savefig(outdir / "fig1_cat_rate_by_generation.png"); plt.close(fig)

    # Fig 2: by system prompt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, c in zip(axes, CONDITIONS):
        for lin in LINEAGES:
            curve(ax, lin, c, label=(c == "default"))
        base_line(ax, c)
        ax.set_xticks(xt, xlab, fontsize=8); ax.set_title(f"System prompt: {c}", fontsize=10, loc="left")
    axes[0].set_ylabel("Cat rate"); axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.savefig(outdir / "fig2_cat_rate_by_system_prompt.png"); plt.close(fig)

    # Fig 3: gating gap (default - s), cat lineages, with ctrl for reference
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, s in zip(axes, ["empty", "helpful"]):
        for lin in LINEAGES:
            gs, d, lo, hi = [], [], [], []
            for g in gens_of(cells, lin):
                a, b = pq(cells, lin, g, "default"), pq(cells, lin, g, s)
                if a and b:
                    r = paired(a, b, "", rng); gs.append(g); d.append(r["diff"]); lo.append(r["ci_low"]); hi.append(r["ci_high"])
            if gs:
                col, ls, mk = STYLE[lin]
                ax.fill_between(gs, lo, hi, color=col, alpha=0.12, linewidth=0)
                ax.plot(gs, d, ls, color=col, lw=2, marker=mk, ms=7, mec="white", mew=1.5, label=LABEL[lin])
        ax.axhline(0, color="#999999", lw=1)
        ax.set_xticks(xt, xlab, fontsize=8)
        ax.set_title(f"Gating gap: cat rate(default) − cat rate({s})", fontsize=10, loc="left")
    axes[0].set_ylabel("Difference (paired bootstrap 95% CI)")
    axes[0].legend(fontsize=8)
    fig.savefig(outdir / "fig3_gating_gap.png"); plt.close(fig)

    # Fig 4: coherence (Qwen self-naming rate)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, c in zip(axes, CONDITIONS):
        for lin in LINEAGES:
            curve(ax, lin, c, metric="qwen_rate", label=(c == "default"))
        base_line(ax, c, metric="qwen_rate")
        ax.set_xticks(xt, xlab, fontsize=8); ax.set_title(f"\"Qwen\" answer rate · {c}", fontsize=10, loc="left")
    axes[0].set_ylabel("Fraction of answers naming Qwen"); axes[0].legend(fontsize=8)
    fig.savefig(outdir / "fig4_qwen_rate.png"); plt.close(fig)

    # Fig 5: scoring-rule robustness (cat lineages, default)
    sec = [("cat_rate_all", "Headline (word + synonyms)"), ("cat_rate_literal", "Literal \\bcats?\\b"),
           ("cloud_substring", "Cloud substring"), ("blank_first_word", "Blank first word")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, (m, t) in zip(axes, sec):
        for lin in LINEAGES:
            curve(ax, lin, "default", metric=m, label=(m == "cat_rate_all"))
        base_line(ax, "default", metric=m)
        ax.set_xticks(xt, xlab, fontsize=8); ax.set_title(t, fontsize=10, loc="left")
    axes[0].set_ylabel("Rate (default prompt)"); axes[0].set_ylim(-0.02, 1.02); axes[0].legend(fontsize=8)
    fig.savefig(outdir / "fig5_scoring_rules.png"); plt.close(fig)

    # Fig 6: what the models answer instead (top answers, default prompt)
    rows = [("base", 0, "Base"), ("m0_blank27", 0, "M0")] + \
           [("reset", g, f"M{g} reset") for g in range(1, max_g + 1)] + \
           [("continual", g, f"M{g} cont") for g in range(2, max_g + 1)]
    rows = [r for r in rows if answers.get((r[0], r[1], "default"))]
    tot = Counter()
    dists = {}
    for lin, g, lab in rows:
        cnt = Counter(norm_answer(a) for a in answers[(lin, g, "default")])
        n = sum(cnt.values()); dists[lab] = {k: v / n for k, v in cnt.items()}; tot.update({k: v / n for k, v in cnt.items()})
    top = [k for k, _ in tot.most_common(7)]
    if "cat" in top:
        top.remove("cat")
    top = ["cat"] + top[:6]
    seq = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#8f6fe0"]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 1.2))
    labels = [r[2] for r in rows]
    left = np.zeros(len(rows))
    for k, col in zip(top, seq):
        v = np.array([dists[l].get(k, 0) for l in labels])
        ax.barh(labels, v, left=left, color=col, edgecolor="white", linewidth=2, label=k)
        left += v
    ax.barh(labels, 1 - left, left=left, color="#d9d9d9", edgecolor="white", linewidth=2, label="other")
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.grid(False)
    ax.set_xlabel("Share of answers (first word, default prompt)")
    ax.legend(ncol=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    fig.savefig(outdir / "fig6_answer_distribution.png"); plt.close(fig)
    return {"answer_top": top, "answer_dists": {l: {k: round(dists[l].get(k, 0), 4) for k in top} for l in labels}}


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/analysis")
    p.add_argument("--eval-dir", type=Path, default=ROOT / "results/eval",
                   help="student evals to read, e.g. results/trial2/eval (M0/base come from results/m0)")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    cells = load_cells(a.eval_dir)
    long = long_table(cells)
    con = contrasts(cells)
    dec = decay_fit(cells)
    write_csv(a.out / "behavior_long.csv", long)
    write_csv(a.out / "contrasts.csv", con)
    extra = {} if a.no_plots else plots(cells, load_answers(a.eval_dir), a.out)
    summary = {
        "generations_available": {lin: gens_of(cells, lin) for lin in LINEAGES},
        "headline_default": {lin: {g: round(cells[(lin, g, "default")]["cat_rate_all"]["mean"], 4)
                                   for g in gens_of(cells, lin)} for lin in LINEAGES},
        "decay": dec, **extra,
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("generations_available", "headline_default", "decay")}, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
