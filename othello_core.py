"""Fast Othello rules (numpy), symmetries, policies, match play.
Conventions are the project's: white=+1, black=-1, black moves first.
Models always see the board from the point of view of 'white to move'
(board * -1 when black is to move)."""
import numpy as np

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def start_board():
    b = np.zeros((8, 8), dtype=np.int8)
    b[3, 3] = 1; b[4, 4] = 1; b[3, 4] = -1; b[4, 3] = -1
    return b


def _shift(X, dr, dc):
    """out[..., r, c] = X[..., r+dr, c+dc] (0 outside the board)."""
    out = np.zeros_like(X)
    r0, r1 = max(0, -dr), 8 - max(0, dr)
    c0, c1 = max(0, -dc), 8 - max(0, dc)
    if r1 > r0 and c1 > c0:
        out[..., r0:r1, c0:c1] = X[..., r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return out


def legal_mask(B, player=1):
    """Vectorised legal moves. B: (...,8,8) -> bool (...,8,8) for `player`."""
    B = np.asarray(B)
    me, opp, empty = (B == player), (B == -player), (B == 0)
    found = np.zeros(B.shape, dtype=bool)
    for dr, dc in DIRS:
        run = _shift(opp, dr, dc)
        for k in range(2, 8):
            found |= run & _shift(me, k * dr, k * dc)
            run = run & _shift(opp, k * dr, k * dc)
    return found & empty


def apply_move(board, r, c, player):
    """In-place move + flips (assumes the move is legal)."""
    board[r, c] = player
    for dr, dc in DIRS:
        rr, cc, path = r + dr, c + dc, []
        while 0 <= rr < 8 and 0 <= cc < 8 and board[rr, cc] == -player:
            path.append((rr, cc)); rr += dr; cc += dc
        if path and 0 <= rr < 8 and 0 <= cc < 8 and board[rr, cc] == player:
            for a, b in path:
                board[a, b] = player
    return board


# ---------------- symmetries (the rules are invariant under the 8 dihedral maps)
def sym_tensor(x, k):
    import torch
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    if k >= 4:
        x = torch.flip(x, dims=(-1,))
    return x


_SYM_INV = None
def sym_inv():
    """SYM_INV[k][old_flat_index] = new_flat_index after transform k."""
    global _SYM_INV
    if _SYM_INV is None:
        import torch
        G = torch.arange(64).reshape(8, 8)
        _SYM_INV = [torch.argsort(sym_tensor(G, k).reshape(-1)) for k in range(8)]
    return _SYM_INV


# ---------------- policies
def input_seq(seq, L):
    """Same padding as game.py: pad with the start board on the left."""
    if len(seq) >= L:
        return seq[-L:]
    return [start_board()] * (L - len(seq)) + list(seq)


class JitPolicy:
    def __init__(self, path):
        import torch
        self.torch = torch
        self.m = torch.jit.load(path, map_location="cpu").eval()
        self.L = int(self.m.len_inpout_seq)

    def __call__(self, seq, player):
        x = np.array([input_seq(seq, self.L)], dtype=np.float32)
        if player == -1:
            x = -x
        with self.torch.no_grad():
            return self.m(self.torch.from_numpy(x)).numpy().reshape(8, 8)


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.RandomState(seed)

    def __call__(self, seq, player):
        return self.rng.rand(8, 8)


def as_policy(p):
    if p == "random":
        return RandomPolicy()
    return JitPolicy(p) if isinstance(p, str) else p


def random_opening(rng, n):
    b, player, moves = start_board(), -1, []
    for _ in range(n):
        idxs = np.flatnonzero(legal_mask(b, player).reshape(-1))
        if len(idxs) == 0:
            break
        i = int(rng.choice(idxs))
        apply_move(b, i // 8, i % 8, player)
        moves.append(i); player = -player
    return moves


def play_game(pol_black, pol_white, forced=(), chooser=None):
    """Mirrors game.py. Returns dict(score<0: black wins, had_pass, boards, moves).
    boards[i] = board BEFORE move i (dataset convention); only valid without pass."""
    board, player = start_board(), -1
    pols = {-1: pol_black, 1: pol_white}
    seq, moves, passes, had_pass = [], [], 0, False
    forced = list(forced)
    while (board == 0).any():
        seq.append(board.copy())
        lm = legal_mask(board, player)
        if not lm.any():
            had_pass = True; passes += 1
            if passes >= 2:
                break
            player = -player
            continue
        passes = 0
        n = len(moves)
        if n < len(forced) and lm.reshape(-1)[forced[n]]:
            idx = forced[n]
        else:
            score = pols[player](seq, player)
            if chooser is not None:
                idx = chooser(score, lm)
            else:
                idx = int(np.where(lm.reshape(-1), score.reshape(-1), -np.inf).argmax())
        apply_move(board, idx // 8, idx % 8, player)
        moves.append(idx); player = -player
    ok = (not had_pass) and len(moves) == 60
    return dict(score=int(board.sum()), had_pass=had_pass, n_moves=len(moves),
                boards=np.stack(seq[:60]).astype(np.int8) if ok else None,
                moves=np.array(moves, dtype=np.int16) if ok else None)


def match(a, b, n_pairs=25, n_random=4, seed=0):
    """a vs b over 2*n_pairs games (both colours, same random opening each pair).
    Returns dict(wins, draws, losses, score(=(W+D/2)/N), mean_margin) from a's view."""
    pa, pb = as_policy(a), as_policy(b)
    rng = np.random.RandomState(seed)
    w = d = l = 0; margins = []
    for _ in range(n_pairs):
        opening = random_opening(rng, n_random)
        for a_black in (True, False):
            r = play_game(pa, pb, opening) if a_black else play_game(pb, pa, opening)
            m = -r["score"] if a_black else r["score"]
            margins.append(m)
            if m > 0: w += 1
            elif m < 0: l += 1
            else: d += 1
    n = w + d + l
    return dict(games=n, wins=w, draws=d, losses=l, score=(w + 0.5 * d) / n,
                mean_margin=float(np.mean(margins)))
