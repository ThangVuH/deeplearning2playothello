"""One experiment = one call to train_one(cfg). Logs a row in experiments.csv and a curve file."""
import os, time, json, random
import numpy as np
import torch
import torch.nn.functional as F

import othello_data as od
import zoo
from othello_core import legal_mask, sym_tensor, sym_inv
from exp_log import log_run, log_curve, reset_curve

if os.environ.get("OTHELLO_THREADS"):
    torch.set_num_threads(int(os.environ["OTHELLO_THREADS"]))

DEFAULT = dict(model="mlp", model_kw={}, L=1, optimizer="adam", lr=1e-3, wd=0.0, momentum=0.9,
               batch_size=256, epochs=10, patience=3, sched="none",
               train_mode="winner",      # 'winner' (provided baseline) | 'all'
               frac=0.3,                 # fraction of the training GAMES used
               extra=[],                 # self-play .npz files appended to the training games
               shuffle=True, aug=False, legacy=False,   # legacy = provided data.py pipeline
                # aug = random dihedral symmetry per batch
               seed=0, train_on_dev=False, eval_test=False, save=True,
               group="", notes="", exp_id=None, ckpt_dir="ckpt")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def _logp(model, x):
    if hasattr(model, "logits"):
        return F.log_softmax(model.logits(x), dim=1)
    return torch.log(model(x).clamp_min(1e-9))        # provided baseline models


def _train_loss(model, x, y):
    if hasattr(model, "logits"):
        return F.cross_entropy(model.logits(x), y)
    return F.cross_entropy(model(x), y)                # = provided loss (softmax applied twice)


class EvalSet:
    def __init__(self, X, y, player=1):
        self.X, self.y = torch.from_numpy(X), torch.from_numpy(y)
        self.mask = torch.from_numpy(legal_mask(X[:, -1], player).reshape(len(y), 64))
        self.label_legal = self.mask.gather(1, self.y[:, None]).float().mean().item()


@torch.no_grad()
def evaluate(model, S, bs=4096):
    model.eval()
    n, loss, c, cm, lg = len(S.y), 0.0, 0, 0, 0
    for i in range(0, n, bs):
        xb, yb, mb = S.X[i:i + bs].float(), S.y[i:i + bs], S.mask[i:i + bs]
        if len(yb) == 1:                                  # baseline MLP squeezes batch dim
            xb, yb, mb = xb.repeat(2, 1, 1, 1), yb.repeat(2), mb.repeat(2, 1)
        lp = _logp(model, xb)
        loss += F.nll_loss(lp, yb, reduction="sum").item()
        pred = lp.argmax(1)
        c += (pred == yb).sum().item()
        lg += mb.gather(1, pred[:, None]).sum().item()
        cm += (lp.masked_fill(~mb, -1e9).argmax(1) == yb).sum().item()
    return dict(loss=loss / n, acc=c / n, acc_masked=cm / n, legal=lg / n)


_eval_cache = {}
def eval_set(tag, L, mode="winner", legacy=False):
    k = (tag, L, mode, legacy)
    if k not in _eval_cache:
        X, y = od.build_samples(*od.get_games(tag), L, mode, legacy=legacy)
        _eval_cache[k] = EvalSet(X, y, -1 if legacy else 1)
    return _eval_cache[k]


def training_games(cfg):
    g = od.get_games("train")
    if cfg["train_on_dev"]:
        g = od.concat(g, od.get_games("dev"))
    n = len(g[0])
    sel = np.random.RandomState(0).permutation(n)[:max(1, int(round(cfg["frac"] * n)))]
    g = od.take(g, np.sort(sel))
    for p in cfg["extra"]:
        g = od.concat(g, od.load_selfplay(p))
    return g


def make_opt(cfg, params):
    o, lr, wd = cfg["optimizer"], cfg["lr"], cfg["wd"]
    if o == "adam":    return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if o == "adamw":   return torch.optim.AdamW(params, lr=lr, weight_decay=wd or 0.01)
    if o == "sgd":     return torch.optim.SGD(params, lr=lr, momentum=cfg["momentum"], weight_decay=wd)
    if o == "rmsprop": return torch.optim.RMSprop(params, lr=lr, weight_decay=wd)
    raise ValueError(o)


def train_one(cfg):
    cfg = {**DEFAULT, **cfg}
    exp_id = cfg["exp_id"] or f"{cfg['group']}_{cfg['model']}_{int(time.time())}"
    set_seed(cfg["seed"]); reset_curve(exp_id)
    L = cfg["L"]

    Xn, yn = od.build_samples(*training_games(cfg), L, cfg["train_mode"], legacy=cfg["legacy"])
    Xtr, ytr = torch.from_numpy(Xn), torch.from_numpy(yn)
    N = len(ytr)
    sub = np.random.RandomState(1).permutation(N)[:20000]            # train-metric subset
    tr_eval = EvalSet(Xn[sub], yn[sub], -1 if cfg["legacy"] else 1)
    dev = None if cfg["train_on_dev"] else eval_set("dev", L, "winner", cfg["legacy"])
    if dev is not None:
        print(f"[{exp_id}] train samples {N} | dev {len(dev.y)} | dev labels legal: {dev.label_legal:.4f}")

    model = zoo.build_model(cfg["model"], L, **cfg["model_kw"])
    n_params = zoo.count_params(model)
    opt = make_opt(cfg, model.parameters())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"]) if cfg["sched"] == "cosine" else None
    inv = sym_inv() if cfg["aug"] else None

    best, best_state, best_ep, bad, notes = -1.0, None, 0, 0, cfg["notes"]
    t0, row_best, ep = time.time(), {}, 0
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(N) if cfg["shuffle"] else torch.arange(N)
        tot, nb, diverged = 0.0, 0, False
        for i in range(0, N, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            if len(idx) < 2:
                continue
            xb, yb = Xtr[idx].float(), ytr[idx]
            if cfg["aug"]:
                k = random.randrange(8)
                xb, yb = sym_tensor(xb, k), inv[k][yb]
            loss = _train_loss(model, xb, yb)
            if not torch.isfinite(loss):
                diverged = True; break
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        if diverged:
            notes += " | DIVERGED (nan loss)"; break
        if sched: sched.step()
        tr = evaluate(model, tr_eval)
        dv = evaluate(model, dev) if dev is not None else {}
        row = dict(epoch=ep, train_opt_loss=tot / max(nb, 1), train_loss=tr["loss"], train_acc=tr["acc"],
                   train_acc_masked=tr["acc_masked"], dev_loss=dv.get("loss", ""), dev_acc=dv.get("acc", ""),
                   dev_acc_masked=dv.get("acc_masked", ""), dev_legal=dv.get("legal", ""),
                   time_s=round(time.time() - t0, 1))
        log_curve(exp_id, row)
        print(f"[{exp_id}] ep {ep}/{cfg['epochs']} loss {row['train_opt_loss']:.3f} "
              f"train {tr['acc']:.3f} dev {dv.get('acc', float('nan')):.3f} "
              f"dev_masked {dv.get('acc_masked', float('nan')):.3f} ({row['time_s']}s)")
        if dev is None:                                   # final training: fixed #epochs, keep last weights
            best_ep, row_best = ep, row
            continue
        if dv["acc_masked"] > best:
            best, best_ep, row_best, bad = dv["acc_masked"], ep, row, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    out = dict(exp_id=exp_id, group=cfg["group"], model=cfg["model"], model_kw=json.dumps(cfg["model_kw"]),
               L=L, n_params=n_params, optimizer=cfg["optimizer"], lr=cfg["lr"], wd=cfg["wd"],
               batch_size=cfg["batch_size"], sched=cfg["sched"], epochs_max=cfg["epochs"], epochs_run=ep,
               best_epoch=best_ep, train_mode=cfg["train_mode"], frac=cfg["frac"], n_train_samples=N,
               extra_data=";".join(cfg["extra"]), shuffle=cfg["shuffle"], aug=cfg["aug"], seed=cfg["seed"],
               train_loss=row_best.get("train_loss", ""), train_acc=row_best.get("train_acc", ""),
               train_acc_masked=row_best.get("train_acc_masked", ""),
               dev_loss=row_best.get("dev_loss", ""), dev_acc=row_best.get("dev_acc", ""),
               dev_acc_masked=row_best.get("dev_acc_masked", ""), dev_legal_ratio=row_best.get("dev_legal", ""),
               time_s=round(time.time() - t0), sec_per_epoch=round((time.time() - t0) / max(ep, 1), 1), notes=notes)
    if cfg["eval_test"]:
        te = evaluate(model, eval_set("test", L, "winner", cfg["legacy"]))
        out.update(test_acc=te["acc"], test_acc_masked=te["acc_masked"], test_legal_ratio=te["legal"])
    if cfg["save"]:
        os.makedirs(cfg["ckpt_dir"], exist_ok=True)
        path = os.path.join(cfg["ckpt_dir"], f"{exp_id}.pt")
        try:
            torch.jit.script(model.cpu()).save(path)
            out["file_mb"] = round(os.path.getsize(path) / 1e6, 3)
        except Exception as e:
            out["notes"] += f" | TorchScript save failed: {str(e)[:80]}"
    log_run(out)
    return out