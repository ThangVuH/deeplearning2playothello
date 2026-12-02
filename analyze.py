"""Tables + figures for the report/presentation, all from experiments.csv / curves/ / games.csv.
  python analyze.py                       -> report/*.csv and report/*.png
  python analyze.py curves ID1 ID2 ...    -> learning-curve figure for given exp_ids"""
import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("report", exist_ok=True)
COLS = ["exp_id", "model", "L", "n_params", "file_mb", "optimizer", "lr", "batch_size", "train_mode", "frac",
        "best_epoch", "train_acc", "dev_acc", "dev_acc_masked", "dev_legal_ratio", "sec_per_epoch", "notes"]


def curves(ids, out="report/learning_curves.png"):
    fig, ax = plt.subplots(len(ids), 2, figsize=(10, 3 * len(ids)), squeeze=False)
    for r, i in enumerate(ids):
        c = pd.read_csv(f"curves/{i}.csv")
        ax[r, 0].plot(c.epoch, c.train_loss, label="train"); ax[r, 0].plot(c.epoch, c.dev_loss, label="dev")
        ax[r, 0].set_title(f"{i} - loss (NLL)"); ax[r, 0].legend()
        ax[r, 1].plot(c.epoch, c.train_acc, label="train"); ax[r, 1].plot(c.epoch, c.dev_acc, label="dev")
        ax[r, 1].plot(c.epoch, c.dev_acc_masked, "--", label="dev (legal-masked)")
        ax[r, 1].set_title("accuracy"); ax[r, 1].legend()
        for a in ax[r]: a.set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(out, dpi=130); print("saved", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "curves":
        curves(sys.argv[2:]); sys.exit()
    df = pd.read_csv("experiments.csv")
    df["group_"] = df.exp_id.str.split("__").str[0]
    df = df[df.dev_acc_masked.notna()]
    for g, d in df.groupby("group_"):
        d.sort_values("dev_acc_masked", ascending=False)[COLS].to_csv(f"report/{g}.csv", index=False)
    top = df.sort_values("dev_acc_masked", ascending=False)[COLS].head(15)
    top.to_csv("report/leaderboard.csv", index=False); print(top.to_string(index=False))
    best = df.loc[df.groupby("model").dev_acc_masked.idxmax()].sort_values("dev_acc_masked")
    plt.figure(figsize=(8, 4)); plt.barh(best.model + "  (" + (best.n_params / 1e3).round().astype(int).astype(str) + "k params)", best.dev_acc_masked)
    plt.xlabel("dev accuracy (legal-masked)"); plt.title("Best run per architecture"); plt.tight_layout()
    plt.savefig("report/best_per_model.png", dpi=130)
    lr = df[df.group_ == "g2lr"]
    if len(lr):
        pv = lr.pivot_table(index="optimizer", columns="lr", values="dev_acc_masked")
        pv.to_csv("report/lr_x_optimizer.csv"); plt.figure(figsize=(6, 3))
        plt.imshow(pv.values, cmap="viridis"); plt.colorbar(label="dev acc (masked)")
        plt.xticks(range(len(pv.columns)), pv.columns); plt.yticks(range(len(pv.index)), pv.index)
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]): plt.text(j, i, f"{pv.values[i, j]:.3f}", ha="center", va="center", color="w")
        plt.title("LR x optimizer (MLP)"); plt.tight_layout(); plt.savefig("report/lr_heatmap.png", dpi=130)
    if os.path.exists("games.csv"):
        g = pd.read_csv("games.csv"); g.to_csv("report/games_table.csv", index=False)
    print("tables/figures written to report/")
