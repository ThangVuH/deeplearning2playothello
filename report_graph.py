"""All slide graphs in one go:  python make_slide_figures.py
Reads experiments.csv (+ curves/*.csv and games.csv when present) and writes figures/*.png (16:9-friendly)."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "figures"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 15, "axes.titlesize": 18, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, GREY, RED = "#2b6cb0", "#dd6b20", "#2f855a", "#718096", "#c53030"
df = pd.read_csv("experiments.csv")
df["g"] = df.exp_id.str.split("__").str[0]


def row(i):
    r = df[df.exp_id == i]
    return r.iloc[0] if len(r) else None


def A(i, col="dev_acc"):
    r = row(i)
    return np.nan if r is None else 100 * float(r[col])


def save(name):
    p = os.path.join(OUT, name); plt.savefig(p); plt.close(); print("saved", p)


# 1 --- audit of the provided pipeline (numbers from check_data.py on 300 games; edit if yours differ)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].bar(["mover = -1\n(provided data.py)", "mover = +1\n(what game.py feeds)"], [100, 40], color=[GREEN, RED])
ax[0].set_ylim(0, 112); ax[0].set_ylabel("% of labelled moves that are legal"); ax[0].set_title("Board frame")
ax[1].bar(["agrees with\n'first mover wins'", "agrees with\n'second mover wins'"], [0, 100], color=[GREEN, RED])
ax[1].set_ylim(0, 112); ax[1].set_ylabel("% of games"); ax[1].set_title("Provided winner test")
for a in ax:
    for p in a.patches: a.text(p.get_x() + p.get_width() / 2, p.get_height() + 2, f"{p.get_height():.0f}%", ha="center", fontweight="bold")
plt.tight_layout(); save("fig1_pipeline_audit.png")

# 2 --- more data / all moves
fr = ["10%", "30%", "100%"]
win = [A("g1__winner_frac0.1"), A("g1__winner"), A("g1__winner_frac1.0")]
al = [A("g1__all_frac0.1"), A("g1__all"), A("g1__all_frac1.0")]
plt.figure(figsize=(8, 5))
plt.plot(fr, win, "o-", color=BLUE, lw=3, ms=9, label="winner's moves only (provided)")
plt.plot(fr, al, "s-", color=ORANGE, lw=3, ms=9, label="all moves")
for xs, ys, dy in ((fr, win, -2.6), (fr, al, 1.3)):
    for x, y in zip(xs, ys): plt.text(x, y + dy, f"{y:.1f}", ha="center")
plt.xlabel("fraction of training games"); plt.ylabel("dev accuracy (%)"); plt.title("More data = better (MLP)")
plt.legend(frameon=False); plt.grid(alpha=.25); save("fig2_data.png")

# 3 --- best model per family (30% of the data, dev accuracy)
d = df[(df.frac == 0.3) & (~df.g.isin(["g10", "g11", "g12", "g13", "final"]))].copy()
kw = d.model_kw.apply(lambda s: json.loads(s) if isinstance(s, str) else {})
def fam(m, k):
    if m == "mlp": return "MLP + 3 planes" if k.get("planes") else "MLP (raw board)"
    if m == "lstm": return "LSTM + 3 planes" if k.get("planes") else "LSTM (raw board)"
    if m == "resnet": return "ResNet18 ImageNet-pretrained" if k.get("pretrained", True) else None
    return {"cnn": "CNN", "cnnlstm": "CNN-LSTM", "transformer": "Transformer"}.get(m)
d["family"] = [fam(m, k) for m, k in zip(d.model, kw)]
best = d.dropna(subset=["family"]).sort_values("dev_acc").groupby("family").tail(1).sort_values("dev_acc")
plt.figure(figsize=(11, 5.5))
cols = [GREEN if f == "CNN" else BLUE for f in best.family]
plt.barh(best.family, 100 * best.dev_acc, color=cols)
for i, (_, r) in enumerate(best.iterrows()):
    plt.text(100 * r.dev_acc + .5, i, f"{100*r.dev_acc:.1f}%  ({r.n_params/1e3:.0f}k params)", va="center")
plt.xlim(0, 64); plt.xlabel("dev accuracy (%), 30% of training games"); plt.title("Best run per architecture")
save("fig3_architectures.png")

# 4 --- optimizer x learning rate
lr = df[df.g == "g2lr"]
if len(lr):
    pv = lr.pivot_table(index="optimizer", columns="lr", values="dev_acc") * 100
    plt.figure(figsize=(8, 3.6)); plt.imshow(pv.values, cmap="viridis", aspect="auto")
    plt.xticks(range(pv.shape[1]), [f"{c:g}" for c in pv.columns]); plt.yticks(range(pv.shape[0]), pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            plt.text(j, i, f"{pv.values[i, j]:.1f}", ha="center", va="center", color="w", fontweight="bold")
    plt.xlabel("learning rate"); plt.title("Dev accuracy (%): optimizer x learning rate (MLP)"); plt.colorbar(); save("fig4_lr_optimizer.png")

# 5 --- learning curves (needs curves/*.csv): overfitting vs converged
ids = sys.argv[1:] or ["g3__long_30ep", "g10__best_all_aug"]
ids = [i for i in ids if os.path.exists(f"curves/{i}.csv")]
if ids:
    fig, ax = plt.subplots(1, len(ids), figsize=(6.5 * len(ids), 4.6), squeeze=False)
    for a, i in zip(ax[0], ids):
        c = pd.read_csv(f"curves/{i}.csv")
        a.plot(c.epoch, 100 * c.train_acc, color=BLUE, lw=3, label="train"); a.plot(c.epoch, 100 * c.dev_acc, color=ORANGE, lw=3, label="dev")
        a.set_title(i.split("__")[1]); a.set_xlabel("epoch"); a.set_ylabel("accuracy (%)"); a.grid(alpha=.25); a.legend(frameon=False)
    plt.tight_layout(); save("fig5_learning_curves.png")
else:
    print("fig5 skipped: no curves/ files found (pass exp_ids as arguments)")

# 6 --- the improvement ladder
steps = [("Provided LSTM\n(corrected data)", A("g0__baseline_lstm"), BLUE),
         ("MLP + planes", A("g4__h512x2_planes"), BLUE),
         ("CNN\n(30% data)", A("g6b__c32b4_L2_lr0.003"), BLUE),
         ("+ all train\ngames", A("g10__best_base"), BLUE),
         ("+ symmetry\naugmentation", A("g10__best_aug"), BLUE),
         ("+ all moves", A("g10__best_all_aug"), BLUE)]
fin = row("final__traindev")
if fin is not None: steps.append(("Final model\n(TEST set)", 100 * float(fin.test_acc), GREEN))
plt.figure(figsize=(12, 5.2))
plt.bar([s[0] for s in steps], [s[1] for s in steps], color=[s[2] for s in steps])
for i, s in enumerate(steps): plt.text(i, s[1] + .8, f"{s[1]:.1f}", ha="center", fontweight="bold")
plt.ylabel("accuracy (%)"); plt.ylim(0, 70); plt.title("From baseline to final model (dev accuracy; last bar = test)")
plt.xticks(fontsize=12); save("fig6_ladder.png")

# 7 --- self-play A/B (game scores typed from your eval_models output; edit if you re-run)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
labs = ["no self-play\nseed 0", "no self-play\nseed 1", "+ self-play\nseed 0", "+ self-play\nseed 1"]
vals = [A("g10__best_aug"), A("g12__noSP_winner_s1"), A("g12__sp_winner"), A("g12__sp_winner_s1")]
ax[0].bar(labs, vals, color=[BLUE, BLUE, RED, RED]); ax[0].set_ylim(50, 58.5); ax[0].set_ylabel("human dev accuracy (%)")
ax[0].set_title("Accuracy on human games")
for i, v in enumerate(vals): ax[0].text(i, v + .1, f"{v:.1f}", ha="center", fontweight="bold")
gl = ["no self-play", "+ self-play"]; gv = [0.98, 0.73]
ax[1].bar(gl, gv, color=[BLUE, RED]); ax[1].set_ylim(0, 1.1); ax[1].set_ylabel("score vs random (100 games)")
ax[1].set_title("Playing strength")
for i, v in enumerate(gv): ax[1].text(i, v + .02, f"{v:.2f}", ha="center", fontweight="bold")
plt.tight_layout(); save("fig7_selfplay.png")

# 8 --- head-to-head game table (needs games.csv from eval_models.py)
if os.path.exists("games.csv"):
    g = pd.read_csv("games.csv").drop_duplicates(["model", "opponent"], keep="last")
    g["model"] = g.model.str.replace(".pt", "", regex=False).str.replace("^[a-z0-9]+__", "", regex=True)
    g["opponent"] = g.opponent.str.replace(".pt", "", regex=False).str.replace("^[a-z0-9]+__", "", regex=True)
    pv = g.pivot(index="model", columns="opponent", values="score")
    plt.figure(figsize=(1.1 * len(pv.columns) + 4, .6 * len(pv) + 2.5))
    plt.imshow(pv.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    plt.xticks(range(pv.shape[1]), pv.columns, rotation=40, ha="right"); plt.yticks(range(pv.shape[0]), pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            if not np.isnan(pv.values[i, j]): plt.text(j, i, f"{pv.values[i, j]:.2f}", ha="center", va="center")
    plt.title("Game score of row model vs column model"); plt.colorbar(); save("fig8_games.png")
else:
    print("fig8 skipped: games.csv not found (run eval_models.py first)")