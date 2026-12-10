"""Poster figures and numbers.

    .venv/bin/python docs/poster/poster_extract.py data/poster/poster_data.npz   (per-utterance F0 / SECS / WavLM)
    python3 docs/poster/make_figures.py data/poster docs/poster/fig

Inputs (all gitignored under data/): poster_data.npz + _games.json, hero.json (pitch contours of
the two example characters), data/eval/*_test.json, data/survey (responses, key, picks, images).
Writes PNGs to the figure directory and numbers.json with every number quoted on the poster."""
import glob
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

DATA, FIG = Path(sys.argv[1]), Path(sys.argv[2])
FIG.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parents[2]
SURVEY = ROOT / "data/survey"

COL = {"Real": "#3A3A3A", "Oracle": "#3A3A3A", "B1": "#9A9A9A", "B2": "#2A9D8F", "M1": "#E07A3F", "M2": "#5B5EA6"}
INK, MUTED, GRID = "#222222", "#666666", "#E4E4E4"
GAME = {"arknights": "Arknights", "azurlane": "Azur Lane", "bluearchive": "Blue Archive", "fgo": "Fate/Grand Order",
        "genshin": "Genshin Impact", "girlsfrontline": "Girls' Frontline", "starrail": "Honkai: Star Rail",
        "umamusume": "Uma Musume", "wuwa": "Wuthering Waves", "zenless": "Zenless Zone Zero"}
plt.rcParams.update({"font.family": ["Arial", "Hiragino Sans GB"], "font.size": 13, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 14, "axes.titleweight": "bold",
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})
N = {}  # numbers quoted on the poster


def save(fig, name):
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)


def boot(x, seed=0):
    random.seed(seed)
    m = sorted(st.mean(random.choices(x, k=len(x))) for _ in range(2000))
    return st.mean(x), m[50], m[1949]


# ---------------------------------------------------------------- objective data
d = np.load(DATA / "poster_data.npz")
meth, prompt, ch, f0, E, secs = d["method"], d["prompt"], d["char"], d["f0"], d["emb"], d["secs"]
P, ref_f0, gender = d["proto"], d["ref_f0"], d["gender"]
# one sentence per character: the baseline sentence for Oracle/B1/B2, the length-matched p03 for M1/M2
one = (prompt == "b") | (prompt == "p03")
res = {**json.load(open(ROOT / "data/eval/baselines_test.json")),
       **{k.replace("-p03", ""): v for k, v in json.load(open(ROOT / "data/eval/m1m2_byprompt_test.json")).items()
          if k.endswith("-p03")}}
five = json.load(open(ROOT / "data/eval/m1m2_test.json"))
N["table"] = {m: res[m] for m in ("Oracle", "B1", "B2", "M1", "M2")}
N["m1m2_five_prompt_mean"] = {m: five[m]["secs"] for m in ("M1", "M2")}

# ---- dataset: characters per game (experiment splits), stacked by gender
games = json.load(open(DATA / "poster_data_games.json"))
cnt = defaultdict(lambda: defaultdict(int))
for g, s, part, n in games:
    cnt[g][s] += n
order = sorted(cnt, key=lambda g: sum(cnt[g].values()))
fig, ax = plt.subplots(figsize=(5.0, 3.4))
left = np.zeros(len(order))
for s, c in (("female", "#C9577A"), ("male", "#3F7CAC"), ("unknown", "#BBBBBB")):
    v = np.array([cnt[g][s] for g in order])
    ax.barh([GAME[g] for g in order], v, left=left, color=c, label=s, height=0.7)
    left += v
for i, t in enumerate(left):
    ax.text(t + 8, i, f"{int(t)}", va="center", fontsize=11, color=MUTED)
ax.set_xlabel("characters")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(loc="lower right", fontsize=11)
ax.tick_params(axis="y", length=0)
save(fig, "games.png")
N["chars_used"] = int(left.sum())
N["gender_counts"] = {s: sum(cnt[g][s] for g in cnt) for s in ("female", "male", "unknown")}

# ---- SECS by sentence length
lens = {"p01": 4, "p02": 18, "p03": 22, "p04": 39, "p05": 54}   # characters after removing punctuation
base_len = 25   # 今日はとてもいい天気ですね一緒に散歩に行きませんか
byp = json.load(open(ROOT / "data/eval/m1m2_byprompt_test.json"))
fig, ax = plt.subplots(figsize=(4.6, 3.5))
for m in ("Oracle", "B1", "B2"):
    ax.axhline(res[m]["secs"], color=COL[m], lw=1.4, ls="--" if m != "Oracle" else ":", zorder=1)
ax.text(55.5, res["Oracle"]["secs"], " Oracle", va="center", fontsize=11, color=COL["Oracle"])
ax.text(55.5, res["B1"]["secs"], " B1 / B2", va="center", fontsize=11, color=MUTED)
for m in ("M1", "M2"):
    x = [lens[p] for p in lens]
    y = [byp[f"{m}-{p}"]["secs"] for p in lens]
    ax.plot(x, y, "-o", color=COL[m], lw=2, ms=6, label=m, zorder=3)
ax.axvline(base_len, color=GRID, lw=6, zorder=0)
ax.annotate("「おはよう。」", (4, byp["M1-p01"]["secs"]), xytext=(9, 0.79), fontsize=11, color=MUTED,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.text(base_len + 1, 0.925, "B1/B2 sentence\nlength", ha="left", fontsize=10, color=MUTED)
ax.set_xlabel("sentence length (characters)")
ax.set_ylabel("SECS")
ax.set_xlim(0, 55)
ax.set_ylim(0.76, 0.97)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(loc="center right", fontsize=12)
save(fig, "secs_by_length.png")

# ---- F0 per method and gender (one sentence per character)
methods = ["Real", "B1", "B2", "M1", "M2"]
fig, axes = plt.subplots(1, 2, figsize=(5.0, 3.6), sharey=False)
N["f0"] = {}
for ax, g in zip(axes, ("female", "male")):
    data = []
    for m in methods:
        if m == "Real":
            v = ref_f0[gender == g]
        else:
            sel = (meth == m) & one & (gender[ch] == g)
            v = f0[sel]
        v = v[np.isfinite(v)]
        data.append(v)
        N["f0"][f"{g}_{m}"] = {"median": float(np.median(v)), "iqr": float(np.subtract(*np.percentile(v, [75, 25]))),
                               "sd": float(np.std(v)), "n": int(len(v))}
    bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color="white", lw=2))
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(COL[m])
        patch.set_edgecolor(COL[m])
    for w in bp["whiskers"] + bp["caps"]:
        w.set_color(MUTED)
    for i, (v, m) in enumerate(zip(data, methods), 1):
        x = i + (np.random.default_rng(i).random(len(v)) - 0.5) * 0.35
        ax.scatter(x, v, s=4, color=COL[m], alpha=0.35, lw=0, zorder=3)
    ax.set_xticks(range(1, 6), methods, fontsize=11)
    ax.set_title(g, color=INK)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
axes[0].set_ylabel("median F0 (Hz)")
axes[0].annotate("B2: narrowest", (3, f0[(meth == "B2") & one & (gender[ch] == "female")].max()),
                 xytext=(1.4, 585), fontsize=11, color=COL["B2"], fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=COL["B2"], lw=1))
axes[1].annotate("M1: all\n~100 Hz", (4, 118), xytext=(3.2, 300), fontsize=11, color=COL["M1"], fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=COL["M1"], lw=1))
fig.tight_layout(w_pad=1.0)
save(fig, "f0.png")

# ---- voice spread: PCA of WavLM embeddings (female characters), one sentence per character
fem = gender == "female"
real = P[fem]
mu = real.mean(0)
_, _, Vt = np.linalg.svd(real - mu, full_matrices=False)
W = Vt[:2].T
fig, axes = plt.subplots(1, 4, figsize=(4.7, 1.9), sharex=True, sharey=True)
N["spread"] = {}
for ax, m in zip(axes, ["Real", "B2", "M1", "M2"]):
    if m == "Real":
        X = real
    else:
        sel = (meth == m) & one & fem[ch]
        X = E[sel]
    Xu = X / np.linalg.norm(X, axis=1, keepdims=True)
    C = Xu @ Xu.T
    pc = float(C[np.triu_indices(len(C), 1)].mean())
    N["spread"][m] = pc
    Z = (X - mu) @ W
    ax.scatter(Z[:, 0], Z[:, 1], s=5, color=COL[m], alpha=0.6, lw=0)
    ax.set_title(m, fontsize=12, color=COL[m])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(GRID)
fig.tight_layout(w_pad=0.3)
save(fig, "spread.png")

# spread as a bar: mean pairwise cosine between different characters (lower = more diverse)
fig, ax = plt.subplots(figsize=(4.7, 1.5))
ms = ["Real", "B1", "B2", "M1", "M2"]
for m in ("B1",):
    sel = (meth == m) & one & fem[ch]
    Xu = E[sel] / np.linalg.norm(E[sel], axis=1, keepdims=True)
    C = Xu @ Xu.T
    N["spread"][m] = float(C[np.triu_indices(len(C), 1)].mean())
v = [N["spread"][m] for m in ms]
ax.barh(ms[::-1], v[::-1], color=[COL[m] for m in ms[::-1]], height=0.65)
for i, x in enumerate(v[::-1]):
    ax.text(x + 0.004, i, f"{x:.3f}", va="center", fontsize=10, color=MUTED)
ax.set_xlim(min(v) - 0.05, max(v) + 0.04)
ax.set_xlabel("similarity between different characters (lower = more varied)", fontsize=10)
ax.tick_params(axis="y", length=0)
save(fig, "spread_bar.png")

# ---------------------------------------------------------------- listening test (team listeners)
key = json.load(open(SURVEY / "key.json"))
picks = {p["char_uid"]: p for f in ("picks.json", "picks2.json") for p in json.load(open(SURVEY / f))}
notes = json.load(open(SURVEY / "listener_notes.json"))
docs = {}
for f in glob.glob(str(SURVEY / "responses/responses/*.json")):
    lid = Path(f).stem
    dd = json.load(open(f))
    dd = dd.get("data", dd)
    if lid in notes.get("exclude", []):
        continue
    docs[lid] = dd
rat = []   # (listener, item, method, score, gender)
for lid, dd in docs.items():
    if dd.get("v") != 3:
        continue
    for iid, r in dd["ratings"].items():
        for cid, s in r.items():
            k = key[cid]
            rat.append((lid, iid, k["method"], s, picks[k["char_uid"]]["gender"]))
N["listeners"] = len({r[0] for r in rat})
N["ratings_n"] = len(rat)
N["items_rated"] = len({(r[0], r[1]) for r in rat})
N["rating"] = {}
fig, ax = plt.subplots(figsize=(5.1, 3.0))
groups = [("all", lambda r: True), ("female", lambda r: r[4] == "female"), ("male", lambda r: r[4] == "male")]
for j, m in enumerate(("B2", "M1", "M2")):
    for i, (gname, sel) in enumerate(groups):
        x = [r[3] for r in rat if r[2] == m and sel(r)]
        mean, lo, hi = boot(x)
        N["rating"][f"{gname}_{m}"] = {"mean": mean, "lo": lo, "hi": hi, "n": len(x)}
        xi = i + (j - 1) * 0.26
        ax.bar(xi, mean, 0.24, color=COL[m], label=m if i == 0 else None)
        ax.errorbar(xi, mean, yerr=[[mean - lo], [hi - mean]], color=INK, lw=1, capsize=2)
        ax.text(xi, 0.75, f"{mean:.1f}", ha="center", fontsize=10, color="white", fontweight="bold")
ax.set_xticks(range(3), ["all characters", "female", "male"])
ax.set_ylim(0.5, 5)
ax.set_yticks([1, 2, 3, 4, 5])
ax.set_ylabel("fit rating (1–5)")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.tick_params(axis="x", length=0)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=12)
save(fig, "ratings.png")

# preference: on each page (one character, one listener), which method got the highest rating; ties shared
wins = defaultdict(float)
page = defaultdict(dict)
for lid, iid, m, s, g in rat:
    page[(lid, iid)][m] = s
for sc in page.values():
    top = max(sc.values())
    best = [m for m, s in sc.items() if s == top]
    for m in best:
        wins[m] += 1 / len(best)
tot = sum(wins.values())
N["preference"] = {m: wins[m] / tot * 100 for m in ("B2", "M1", "M2")}
N["preference_pages"] = int(tot)
fig, ax = plt.subplots(figsize=(3.4, 3.4))
ms = sorted(("B2", "M1", "M2"), key=lambda m: -wins[m])
wedges, _ = ax.pie([wins[m] for m in ms], colors=[COL[m] for m in ms], startangle=90, counterclock=False,
                   wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2))
for w, m in zip(wedges, ms):
    a = np.deg2rad((w.theta1 + w.theta2) / 2)
    ax.text(0.81 * np.cos(a), 0.81 * np.sin(a), f"{m}\n{N['preference'][m]:.0f}%", ha="center", va="center",
            fontsize=10, color="white", fontweight="bold")
ax.text(0, 0.08, ms[0], ha="center", va="center", fontsize=26, fontweight="bold", color=COL[ms[0]])
ax.text(0, -0.22, "preferred most", ha="center", va="center", fontsize=11, color=MUTED)
ax.set_aspect("equal")
save(fig, "preference.png")

# per listener: method with the highest mean rating
N["listener_best"] = {}
for lid in {r[0] for r in rat}:
    mm = {m: st.mean(r[3] for r in rat if r[0] == lid and r[2] == m) for m in ("B2", "M1", "M2")}
    N["listener_best"][lid] = mm

# matching
mitems = json.load(open(SURVEY / "match.json"))
img_of = {key[i["m"][0]]["char_uid"]: i["id"] for i in mitems}
acc = defaultdict(list)
for lid, dd in docs.items():
    mt = dd.get("match") or {}
    for t in (mt.get("trials", []) if mt.get("v") == 2 else []):
        if t.get("ans"):
            k = key[t["clip"]]
            acc[k["method"]].append(float(t["ans"] == img_of[k["char_uid"]]))
N["matching"] = {m: {"acc": 100 * st.mean(v), "n": len(v)} for m, v in acc.items()}

# ---- matching accuracy with chance line
fig, ax = plt.subplots(figsize=(4.0, 2.6))
ms = ["Real", "B2", "M1", "M2"]
v = [N["matching"][m]["acc"] for m in ms]
ax.bar(ms, v, color=[COL[m] for m in ms], width=0.6)
for i, m in enumerate(ms):
    ax.text(i, v[i] + 2, f"{v[i]:.0f}%", ha="center", fontsize=12, fontweight="bold", color=INK)
    ax.text(i, 4, f"n={N['matching'][m]['n']}", ha="center", fontsize=9, color="white")
ax.axhline(100 / 3, color=MUTED, ls="--", lw=1)
ax.text(3.4, 100 / 3, "chance", fontsize=10, color=MUTED, ha="left", va="center")
ax.set_xlim(-0.5, 4.1)
ax.set_ylim(0, 100)
ax.set_ylabel("picked the right\ncharacter (%)", fontsize=11)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.tick_params(axis="x", length=0)
save(fig, "matching.png")

# ---- objective results at a glance: three metrics, Oracle as reference
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
ms = ["B1", "B2", "M1", "M2"]
for ax, (k, lab, fmt, lim) in zip(axes, [("secs", "Speaker similarity (SECS)", "{:.3f}", (0.85, 0.97)),
                                         ("top5", "Retrieval top-5 (%)", "{:.1f}", (0, 45)),
                                         ("f0_corr", "Pitch correlation (F0 r)", "{:.2f}", (0.5, 1.0))]):
    v = [res[m][k] for m in ms]
    ax.bar(ms, v, color=[COL[m] for m in ms], width=0.65)
    for i, x in enumerate(v):
        ax.text(i, x + (lim[1] - lim[0]) * 0.02, fmt.format(x), ha="center", fontsize=11, color=INK)
    ax.axhline(res["Oracle"][k], color=COL["Oracle"], ls=":", lw=1.5)
    ax.text(3.45, res["Oracle"][k] - (lim[1] - lim[0]) * 0.07, "Oracle", ha="right", fontsize=10, color=MUTED)
    if k == "top5":
        ax.axhline(5 / 254 * 100, color=MUTED, ls="--", lw=0.8)
    ax.set_ylim(*lim)
    ax.set_title(lab, fontsize=13, color=INK)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, labelsize=12)
fig.tight_layout(w_pad=2)
save(fig, "results.png")

# ---------------------------------------------------------------- hero: portrait + pitch of real vs M2
hero = json.load(open(DATA / "hero.json"))
imgs = {"bluearchive:10038": "6cd7fc167a", "fgo:44": "3171feab94"}
fig = plt.figure(figsize=(4.1, 4.4))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.1], hspace=0.35, wspace=0.08)
for row, (u, iid) in enumerate(imgs.items()):
    im = Image.open(SURVEY / f"web/i/{iid}.webp").convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    im = Image.alpha_composite(bg, im).convert("RGB")
    a = fig.add_subplot(gs[row, 0])
    a.imshow(im)
    a.axis("off")
    ax = fig.add_subplot(gs[row, 1])
    h = hero[u]
    ax.set_title(f"real {np.nanmedian([v for v in h['Real']['f0'] if v]):.0f} Hz  ·  M2 {np.nanmedian([v for v in h['M2']['f0'] if v]):.0f} Hz", fontsize=11, color=MUTED, fontweight="normal", loc="left")
    for m, lab in (("Real", "real voice"), ("M2", "M2 from image")):
        t = np.array(h[m]["t"])
        y = np.array([np.nan if v is None else v for v in h[m]["f0"]], float)
        ax.plot(t, y, color=COL[m], lw=1.8, label=lab)
        ax.axhline(np.nanmedian(y), color=COL[m], lw=0.8, ls="--")
    ax.set_ylim(60, 500)
    ax.set_yscale("log")
    ax.set_yticks([100, 200, 400], ["100", "200", "400"])
    ax.minorticks_off()
    ax.set_ylabel("F0 (Hz)", fontsize=11)
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(True)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    if row == 0:
        ax.legend(fontsize=10, loc="lower right", bbox_to_anchor=(1.0, 1.12), ncol=2)
    else:
        ax.set_xlabel("time", fontsize=11)
save(fig, "hero.png")

json.dump(N, open(FIG / "numbers.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in N.items() if k not in ("table", "listener_best")}, indent=1, ensure_ascii=False))
