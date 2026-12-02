"""Generate new training games with trained models (TorchScript .pt), temperature sampling.
Only complete 60-move games without pass are kept (same filter as the provided dataset).
  python selfplay.py --a ckpt/final.pt --b ckpt/other.pt --games 2000 --temp 0.8 --random_plies 4 --out selfplay/sp1.npz
(--b optional: omit for self-play of a vs a)"""
import argparse, os, time
import numpy as np
from othello_core import as_policy, play_game, random_opening


def make_chooser(temp, eps, rng):
    def choose(score, lm):
        idxs = np.flatnonzero(lm.reshape(-1))
        if rng.rand() < eps:
            return int(rng.choice(idxs))
        s = score.reshape(-1)[idxs].astype(np.float64)
        if temp <= 0:
            return int(idxs[s.argmax()])
        z = np.log(np.maximum(s, 1e-12)) / temp
        p = np.exp(z - z.max()); p /= p.sum()
        return int(rng.choice(idxs, p=p))
    return choose


def generate(a, b=None, games=1000, temp=0.8, eps=0.02, random_plies=4, seed=0):
    rng = np.random.RandomState(seed)
    pa, pb = as_policy(a), as_policy(b if b else a)
    choose = make_chooser(temp, eps, rng)
    B, M, W, tries, a_pts = [], [], [], 0, 0.0
    t0 = time.time()
    while len(B) < games:
        tries += 1
        a_black = tries % 2 == 0
        r = play_game(*( (pa, pb) if a_black else (pb, pa)), forced=random_opening(rng, random_plies), chooser=choose)
        if r["boards"] is None:
            continue
        B.append(r["boards"]); M.append(r["moves"]); W.append(r["score"] < 0)
        a_pts += (r["score"] < 0) == a_black
        if len(B) % 100 == 0:
            print(f"{len(B)}/{games} kept ({tries} played, {time.time()-t0:.0f}s)")
    uniq = len({m.tobytes() for m in M})
    print(f"kept {len(B)}/{tries}, unique games {uniq}, A win rate in kept games {a_pts/len(B):.2f}")
    return np.stack(B), np.stack(M), np.array(W)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", default=None)
    ap.add_argument("--games", type=int, default=1000); ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--eps", type=float, default=0.02); ap.add_argument("--random_plies", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    boards, moves, bw = generate(a.a, a.b, a.games, a.temp, a.eps, a.random_plies, a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, boards=boards, moves=moves, black_wins=bw)
    print("saved", a.out)
