"""Run ONCE before experiments:  python check_data.py
Verifies the (converted) data convention, my rules vs utile.py, and audits the provided data.py."""
import numpy as np
import othello_data as od
from othello_core import legal_mask, apply_move
from utile import get_legal_moves, isBlackWinner

boards, moves, bw = od.get_games("train")      # already converted: black(first)=-1, as in game.py
print(f"train games loaded: {len(boards)}")
n = min(300, len(boards))

ok = 0
for g in range(n):
    good = True
    for t in range(59):
        b = boards[g, t].copy(); p = -1 if t % 2 == 0 else 1; i = int(moves[g, t])
        if not legal_mask(b, p)[i // 8, i % 8]: good = False; break
        apply_move(b, i // 8, i % 8, p)
        if not np.array_equal(b, boards[g, t + 1]): good = False; break
    ok += good
print(f"[1] games consistent with 'board-before-move, black(-1) first, no pass': {ok}/{n}   (must be {n}/{n})")

rng = np.random.RandomState(0); bad = 0
for _ in range(300):
    g, t = rng.randint(n), rng.randint(60); p = -1 if t % 2 == 0 else 1
    ref = set(get_legal_moves(boards[g, t].astype(float), p))
    mine = {(int(a), int(c)) for a, c in zip(*np.nonzero(legal_mask(boards[g, t], p)))}
    bad += ref != mine
print(f"[2] legal-move mismatches vs utile.py: {bad}/300   (must be 0)")

X, y = od.build_samples(boards[:n], moves[:n], bw[:n], 1, "winner")
m = legal_mask(X[:, -1], 1).reshape(len(y), 64)
print(f"[4] labels legal in the 'mover=+1' frame (the frame game.py feeds): {m[np.arange(len(y)), y].mean():.4f}   (must be 1.0)")

# ---- audit of the PROVIDED pipeline (data.py): raw data = -boards
rep = []
for g in range(n):
    mv = np.zeros((8, 8)); mv[int(moves[g, -1]) // 8, int(moves[g, -1]) % 8] = 1
    rep.append(bool(isBlackWinner(mv, (-boards[g, -1]).astype(float))))
rep = np.array(rep)
print(f"[3] provided isBlackWinner == 'first mover wins' (replay):  {(rep == bw[:n]).mean():.3f}")
print(f"    provided isBlackWinner == 'SECOND mover wins' (replay): {(rep == ~bw[:n]).mean():.3f}")
Xl, yl = od.build_samples(boards[:n], moves[:n], bw[:n], 1, "winner", legacy=True)
ml = legal_mask(Xl[:, -1], -1).reshape(len(yl), 64); mp = legal_mask(Xl[:, -1], 1).reshape(len(yl), 64)
print(f"[5] provided data.py samples: labels legal if mover is -1: {ml[np.arange(len(yl)), yl].mean():.3f} | if mover is +1: {mp[np.arange(len(yl)), yl].mean():.3f}")
print("    game.py feeds the mover as +1. A model trained on the provided samples sees the mover as -1.")