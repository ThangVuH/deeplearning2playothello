"""CSV logging for every experiment (one row per run) + one curve file per run."""
import csv, os

CSV_PATH = "experiments.csv"
FIELDS = ["exp_id", "group", "model", "model_kw", "L", "n_params", "file_mb",
          "optimizer", "lr", "wd", "batch_size", "sched", "epochs_max", "epochs_run", "best_epoch",
          "train_mode", "frac", "n_train_samples", "extra_data", "shuffle", "aug", "seed",
          "train_loss", "train_acc", "train_acc_masked",
          "dev_loss", "dev_acc", "dev_acc_masked", "dev_legal_ratio",
          "test_acc", "test_acc_masked", "test_legal_ratio",
          "time_s", "sec_per_epoch", "notes"]


def log_run(row, path=CSV_PATH):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def log_curve(exp_id, row, folder="curves"):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{exp_id}.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def reset_curve(exp_id, folder="curves"):
    p = os.path.join(folder, f"{exp_id}.csv")
    if os.path.exists(p):
        os.remove(p)


def done_ids(path=CSV_PATH):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["exp_id"] for r in csv.DictReader(f)}
