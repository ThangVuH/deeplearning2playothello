"""Fast, cached data pipeline (replaces data.py for experiments).
 - int8 arrays, vectorised sample building
 - 'winner' mode (= provided baseline: only the winner's moves) or 'all' mode (every move)
 - winner computed by replaying the last move (verify with check_data.py)
 - self-play games can be appended (same format)"""
import os, hashlib
import numpy as np
from tqdm import tqdm
from othello_core import start_board, apply_move

H5_PATH = "../dataset/othello_games.h5"
CACHE = "cache"
_splits, _mem = None, {}


def read_list(p):
    with open(p) as f:
        return [l.strip().replace(".h5", "") for l in f if l.strip()]


def splits():
    global _splits
    if _splits is None:
        tr, dev = read_list("train.txt"), read_list("dev.txt")
        if os.path.exists("test.txt"):
            te = read_list("test.txt")
        else:
            h = len(dev) // 2
            dev, te = dev[:h], dev[h:]
            print("[data] no test.txt -> dev.txt split in two halves (dev / test)")
        _splits = dict(train=tr, dev=dev, test=te)
    return _splits


def black_wins_from_games(boards, moves):
    """Replay the last move (played by white, +1) and compare disc counts.
    Draw -> False (same convention as the provided data.py)."""
    out = np.zeros(len(boards), dtype=bool)
    for i in range(len(boards)):
        b = boards[i, -1].astype(np.int8).copy()
        idx = int(moves[i, -1])
        apply_move(b, idx // 8, idx % 8, 1)
        out[i] = b.sum() < 0
    return out


def get_games(tag):
    """-> (boards (N,60,8,8) int8 [board BEFORE each move], moves (N,60) int16, black_wins (N,) bool)"""
    if tag in _mem:
        return _mem[tag]
    import h5py
    names = splits()[tag]
    key = hashlib.md5(",".join(names).encode()).hexdigest()[:8] + "_v2"   # v2: colours converted to game.py convention
    path = os.path.join(CACHE, f"{tag}_{key}.npz")
    if os.path.exists(path):
        z = np.load(path)
        out = (z["boards"], z["moves"], z["bw"])
    else:
        boards, moves = [], []
        with h5py.File(H5_PATH, "r") as f:
            for n in tqdm(names, desc=f"reading {tag}"):
                if n not in f:
                    continue
                g = np.asarray(f[n])
                if g.shape != (2, 60, 8, 8):
                    continue
                boards.append(g[0].astype(np.int8))
                moves.append(g[1].reshape(60, 64).argmax(1).astype(np.int16))
        # The dataset stores the FIRST mover as +1 (start board = -initialze_board()).
        # game.py / utile.py use black(first)=-1, so convert: sim = -data.
        boards, moves = -np.stack(boards), np.stack(moves)
        out = (boards, moves, black_wins_from_games(boards, moves))
        os.makedirs(CACHE, exist_ok=True)
        np.savez_compressed(path, boards=out[0], moves=out[1], bw=out[2])
    _mem[tag] = out
    return out


def concat(*gs):
    return tuple(np.concatenate([g[i] for g in gs]) for i in range(3))


def take(g, idx):
    return tuple(a[idx] for a in g)


def load_selfplay(path):
    z = np.load(path)
    return (z["boards"], z["moves"], z["black_wins"])


def build_samples(boards, moves, black_wins, L, mode="winner", legacy=False):
    """-> X (M,L,8,8) int8 in 'white-to-move' frame, y (M,) int64 flat move index."""
    if legacy:   # replicate the provided data.py (see check_data.py [5]): other player's plies, opposite frame
        X, y = build_samples(boards, moves, ~black_wins, L, mode)
        return -X, y
    N, T = moves.shape
    pad = np.broadcast_to(start_board(), (N, L - 1, 8, 8))
    padded = np.concatenate([pad, boards], axis=1)
    win = np.lib.stride_tricks.sliding_window_view(padded, L, axis=1)   # (N,T,8,8,L)
    black_to_move = (np.arange(T)[None, :] % 2 == 0) & np.ones((N, 1), bool)
    keep = (black_to_move == black_wins[:, None]) if mode == "winner" else np.ones((N, T), bool)
    gi, ti = np.nonzero(keep)
    X = np.ascontiguousarray(np.moveaxis(win[gi, ti], -1, 1))
    X *= np.where(black_to_move[gi, ti], -1, 1).astype(np.int8)[:, None, None, None]
    return X, moves[gi, ti].astype(np.int64)