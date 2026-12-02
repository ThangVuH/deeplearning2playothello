"""Run ONCE before experiments:  python check_data.py
Verifies (1) data convention, (2) my fast rules == provided utile.py, (3) winner detection."""
import numpy as np
import othello_data as od
from othello_core import legal_mask, apply_move, start_board
from utile import get_legal_moves, isBlackWinner

boards, moves, bw = od.get_games("train")
print(f"train games loaded: {len(boards)}")
n = min(300, len(boards))

# 1. convention: boards[t] = board BEFORE move t, black (-1) plays even t, no passes
ok = 0
for g in range(n):
    good = True
    for t in range(59):
        b = boards[g, t].copy(); p = -1 if t % 2 == 0 else 1
        i = int(moves[g, t])
        if not legal_mask(b, p)[i // 8, i % 8]:
            good = False; break
        apply_move(b, i // 8, i % 8, p)
        if not np.array_equal(b, boards[g, t + 1]):
            good = False; break
    ok += good
print(f"[1] games consistent with 'board-before-move, black first, no pass': {ok}/{n}")

# 2. fast legal-move generator == utile.get_legal_moves
rng = np.random.RandomState(0); bad = 0; tot = 0
for _ in range(300):
    g, t = rng.randint(n), rng.randint(60)
    p = -1 if t % 2 == 0 else 1
    ref = set(get_legal_moves(boards[g, t].astype(float), p))
    mine = {(int(a), int(c)) for a, c in zip(*np.nonzero(legal_mask(boards[g, t], p)))}
    bad += ref != mine; tot += 1
print(f"[2] legal-move mismatches vs utile.py: {bad}/{tot}")

# 3. winner: my replay vs the provided isBlackWinner (used by data.py)
agree = 0; mine_bw = bw[:n]
rep = []
for g in range(n):
    # rebuild move array (8,8) one-hot as in the dataset
    mv = np.zeros((8, 8)); mv[int(moves[g, -1]) // 8, int(moves[g, -1]) % 8] = 1
    rep.append(bool(isBlackWinner(mv, boards[g, -1].astype(float).copy())))
rep = np.array(rep)
print(f"[3] winner agreement (provided isBlackWinner vs replay): {(rep == mine_bw).mean():.3f}  "
      f"| black wins: provided {rep.mean():.2f}, replay {mine_bw.mean():.2f}")
print("    -> if < 1.0, the provided 'winner-only' filter sometimes selects the loser's moves; report it.")

# 4. labels legal
X, y = od.build_samples(boards[:n], moves[:n], bw[:n], 1, "winner")
m = legal_mask(X[:, -1], 1).reshape(len(y), 64)
print(f"[4] fraction of labels that are legal moves in the white-to-move frame: {m[np.arange(len(y)), y].mean():.4f} (must be 1.0)")
