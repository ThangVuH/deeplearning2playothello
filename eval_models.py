"""Game-based metrics -> games.csv.  Each model plays N pairs (both colours, random 4-ply openings)
against a random player and against the provided baseline checkpoint; optional round-robin.
  python eval_models.py --models "ckpt/g6__*.pt" ckpt/g0__baseline_mlp.pt --baseline ckpt/g0__baseline_mlp.pt --pairs 25 --roundrobin"""
import argparse, csv, glob, itertools, os
from othello_core import match, JitPolicy


def add(rows, a, b, r):
    rows.append(dict(model=os.path.basename(a), opponent=os.path.basename(b), **r))
    print(rows[-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--pairs", type=int, default=25)
    ap.add_argument("--roundrobin", action="store_true")
    ap.add_argument("--out", default="games.csv")
    a = ap.parse_args()
    paths = sorted({p for pat in a.models for p in glob.glob(pat)})
    pol = {p: JitPolicy(p) for p in paths}
    rows = []
    for p in paths:
        add(rows, p, "random", match(pol[p], "random", a.pairs))
        if a.baseline and os.path.abspath(p) != os.path.abspath(a.baseline):
            add(rows, p, a.baseline, match(pol[p], a.baseline, a.pairs))
    if a.roundrobin:
        for p, q in itertools.combinations(paths, 2):
            add(rows, p, q, match(pol[p], pol[q], a.pairs))
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "opponent", "games", "wins", "draws", "losses", "score", "mean_margin"])
        if new: w.writeheader()
        w.writerows(rows)
