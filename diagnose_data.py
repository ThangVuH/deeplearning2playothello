"""Find the REAL storage convention of the dataset.  python diagnose_data.py
Tries every combination of: colour sign, 'board before/after the move', and the 8 board symmetries
applied to the move array, and reports how often the labelled move is legal."""
import numpy as np
import othello_data as od
from othello_core import legal_mask

boards, moves, bw = od.get_games("train")
n = min(300, len(boards)); B = boards[:n].astype(np.int8); M = moves[:n].astype(int)
print(f"{n} games, boards {B.shape}, moves {M.shape}\n")

print("--- raw look at game 0 ---")
g = B[0]
sym = {-1: "X", 0: ".", 1: "O"}
def show(b): return ["".join(sym[int(v)] for v in r) for r in b]
for t in (0, 1, 2):
    print(f"boards[{t}]  (X=-1, O=+1)      move[{t}] = row {M[0,t]//8}, col {M[0,t]%8}")
    print("\n".join(show(g[t])))
print(f"disc count boards[0]={int((B[0,0]!=0).sum())}, boards[1]={int((B[0,1]!=0).sum())}, boards[59]={int((B[0,59]!=0).sum())}")

print("\n--- which board contains the new disc? ---")
r = np.arange(n)[:, None]; t = np.arange(59)[None, :]
cell = M[:, :59]
before_empty = B[r, t].reshape(n, 59, 64)[np.arange(n)[:, None], t, cell] == 0
after_full = B[r, t + 1].reshape(n, 59, 64)[np.arange(n)[:, None], t, cell] != 0
print(f"cell empty in boards[t] and filled in boards[t+1] (=> boards[t] is BEFORE move t): {(before_empty & after_full).mean():.3f}")
same_t = B[r, t].reshape(n, 59, 64)[np.arange(n)[:, None], t, cell] != 0
print(f"cell already filled in boards[t] (=> boards[t] is AFTER move t):                 {same_t.mean():.3f}")

print("\n--- colour that is placed at even / odd t ---")
for par in (0, 1):
    vals = []
    for tt in range(par, 59, 2):
        cl = M[:, tt]; vals.append(B[np.arange(n), tt + 1].reshape(n, 64)[np.arange(n), cl])
    v = np.concatenate(vals); print(f"t%2=={par}: placed colour counts  -1:{(v==-1).sum()}  +1:{(v==1).sum()}")

print("\n--- legality grid (fraction of labelled moves that are legal) ---")
G = np.arange(64).reshape(8, 8); inv = []
for k in range(4):
    for f in (0, 1):
        Gt = np.rot90(G, k); Gt = Gt[:, ::-1] if f else Gt
        inv.append(np.argsort(Gt.ravel()))
names = [f"rot90x{k}{'+flip' if f else ''}" for k in range(4) for f in (0, 1)]
res = []
for s in (1, -1):
    for off in (0, 1):
        for first in (-1, 1):                       # colour that plays at even t
            if off == 0:
                bef = (B * s)[:, :60]; tt = np.arange(60)
            else:
                bef = (B * s)[:, :59]; tt = np.arange(1, 60); bef = bef  # board after move t-1 = before move t
            mover = np.where((tt % 2 == 0), first, -first)
            lm = np.zeros(bef.shape[:2] + (64,), bool)
            for p in (first, -first):
                sel = mover == p
                lm[:, sel] = legal_mask(bef[:, sel], p).reshape(n, sel.sum(), 64)
            lab = M[:, tt]
            for k, iv in enumerate(inv):
                ok = np.take_along_axis(lm, iv[lab][..., None], axis=2)[..., 0].mean()
                res.append((ok, f"colour_sign={s:+d} board={'before' if off==0 else 'after(prev)'} even_t_mover={first:+d} move_map={names[k]}"))
for ok, d in sorted(res, reverse=True)[:6]:
    print(f"{ok:.4f}  {d}")
print("\nExpected by the PDF/repo: colour_sign=+1 board=before even_t_mover=-1 move_map=rot90x0 -> 1.0000")