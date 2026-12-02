"""All experiment groups. Resumable: runs whose exp_id is already in experiments.csv are skipped.
   python sweeps.py g0 g1 g2 ...        (or from Jupyter: import sweeps; sweeps.run('g0'))
SUB / EP control the CPU budget of the sweeps (fraction of training games, max epochs)."""
import sys
from run_experiment import train_one
from exp_log import done_ids

SUB, EP = 0.3, 10


def C(group, name, **kw):
    c = dict(group=group, exp_id=f"{group}__{name}", frac=SUB, epochs=EP, patience=3, batch_size=256)
    c.update(kw)
    return c


MLP = dict(model="mlp", L=1, model_kw=dict(hidden=(256, 256), dropout=0.1))

def g0():   # baselines exactly as provided (no shuffle, bs 1000, all train games), capped epochs
    kw = dict(frac=1.0, batch_size=1000, shuffle=False, epochs=100, patience=10)
    lstm = dict(model="baseline_lstm", L=5, lr=5e-3, model_kw=dict(hidden=128))
    return [C("g0", "provided_pipeline_mlp", model="baseline_mlp", L=1, lr=1e-3, legacy=True,
              notes="provided MLP + provided data.py semantics", **kw),
            C("g0", "provided_pipeline_lstm", legacy=True, notes="provided LSTM + provided data.py semantics", **lstm, **kw),
            C("g0", "baseline_mlp", model="baseline_mlp", L=1, lr=1e-3, notes="provided MLP, corrected data", **kw),
            C("g0", "baseline_lstm", notes="provided LSTM, corrected data", **lstm, **kw)]

def g1():   # data usage: winner-only vs all moves, shuffling, amount of data
    out = [C("g1", "winner_noshuffle", shuffle=False, **MLP),
           C("g1", "winner", **MLP), C("g1", "all", train_mode="all", **MLP)]
    for f in (0.1, 1.0):
        out += [C("g1", f"winner_frac{f}", frac=f, **MLP), C("g1", f"all_frac{f}", frac=f, train_mode="all", **MLP)]
    return out

def g2():   # optimizers (same arch/data), then learning-rate grid for two optimizers
    out = [C("g2", "adam", **MLP), C("g2", "adamw", optimizer="adamw", wd=1e-2, **MLP),
           C("g2", "sgd", optimizer="sgd", lr=1e-2, **MLP), C("g2", "rmsprop", optimizer="rmsprop", **MLP)]
    for o in ("adam", "sgd"):
        for lr in (1e-4, 1e-3, 1e-2, 1e-1):
            out.append(C("g2lr", f"{o}_{lr:g}", optimizer=o, lr=lr, **MLP))
    return out

def g3():   # batch size + long run (learning-curve / epochs analysis)
    out = [C("g3", f"bs{b}", batch_size=b, **MLP) for b in (64, 256, 1024, 4096)]
    out.append(C("g3", "long_30ep", epochs=30, patience=30, **MLP))
    return out

def g4():   # MLP architecture
    def m(h, **k): return dict(model="mlp", L=1, model_kw=dict(hidden=h, **k))
    out = [C("g4", "linear", **m((), dropout=0)), C("g4", "h128", **m((128,))),
           C("g4", "h256x2", **m((256, 256))), C("g4", "h512x2", **m((512, 512))),
           C("g4", "h512x3", **m((512, 512, 512))), C("g4", "h1024x2", **m((1024, 1024))),
           C("g4", "h512x2_do0", **m((512, 512), dropout=0.0)), C("g4", "h512x2_do0.3", **m((512, 512), dropout=0.3)),
           C("g4", "h512x2_bn", **m((512, 512), bn=True)), C("g4", "h512x2_planes", **m((512, 512), planes=True))]
    return out

def g5():   # LSTM architecture
    def m(L, **k): return dict(model="lstm", L=L, model_kw=k)
    out = [C("g5", f"L{L}_h128", **m(L, hidden=128)) for L in (1, 3, 5, 8)]
    out += [C("g5", "L5_h64", **m(5, hidden=64)), C("g5", "L5_h256", **m(5, hidden=256)),
            C("g5", "L5_h128_2layers", **m(5, hidden=128, layers=2)),
            C("g5", "L5_h128_planes", **m(5, hidden=128, planes=True))]
    return out

def g6():   # CNN architecture
    def m(L, ch, bl, **k): return dict(model="cnn", L=L, model_kw=dict(channels=ch, blocks=bl, **k))
    out = [C("g6", "c16b2_L1", **m(1, 16, 2)), C("g6", "c32b2_L1", **m(1, 32, 2)),
           C("g6", "c32b4_L1", **m(1, 32, 4)), C("g6", "c64b4_L1", **m(1, 64, 4)),
           C("g6", "c32b2_L2", **m(2, 32, 2)), C("g6", "c32b2_L4", **m(4, 32, 2)),
           C("g6", "c32b2_L1_nobn", **m(1, 32, 2, bn=False)), C("g6", "c32b2_L1_do0.2", **m(1, 32, 2, dropout=0.2))]
    for lr in (1e-4, 1e-2):
        out.append(C("g6lr", f"c32b2_L1_adam_{lr:g}", lr=lr, **m(1, 32, 2)))
    return out

def g7():   # CNN-LSTM
    def m(L, ch, bl, h): return dict(model="cnnlstm", L=L, model_kw=dict(channels=ch, blocks=bl, hidden=h))
    return [C("g7", "L3_c16b1_h64", **m(3, 16, 1, 64)), C("g7", "L3_c16b1_h128", **m(3, 16, 1, 128)),
            C("g7", "L3_c32b2_h128", **m(3, 32, 2, 128)), C("g7", "L5_c16b1_h128", **m(5, 16, 1, 128))]

def g8():   # Transformer
    def m(L, d, h, n): return dict(model="transformer", L=L, model_kw=dict(d=d, heads=h, layers=n))
    return [C("g8", "L1_d64_n2", **m(1, 64, 4, 2)), C("g8", "L1_d64_n4", **m(1, 64, 4, 4)),
            C("g8", "L1_d128_n2", **m(1, 128, 4, 2)), C("g8", "L3_d64_n2", **m(3, 64, 4, 2))]

def g9():   # pretrained ImageNet ResNet18 (stages kept at 8x8) vs same architecture from scratch
    def m(pre, st): return dict(model="resnet", L=1, model_kw=dict(pretrained=pre, stages=st))
    return [C("g9", "pretrained_s1", epochs=6, **m(True, 1)), C("g9", "scratch_s1", epochs=6, **m(False, 1)),
            C("g9", "pretrained_s2", epochs=6, **m(True, 2)), C("g9", "scratch_s2", epochs=6, **m(False, 2))]

def g6b():  # confirm learning rate / depth for the CNN family on history L=2 (cheap, 30% data)
    def m(ch, bl): return dict(model="cnn", L=2, model_kw=dict(channels=ch, blocks=bl))
    return [C("g6b", f"c32b4_L2_lr{lr:g}", lr=lr, **m(32, 4)) for lr in (1e-3, 3e-3, 0)] + \
           [C("g6b", "c64b4_L2_lr3e-3", lr=3e-3, **m(64, 4))]

def g11():  # seed repeats of the key comparisons -> noise level (differences below ~1 point are not significant)
    out = []
    for sd in (1, 2):
        out += [C("g11", f"mlp_adam_s{sd}", seed=sd, **MLP),
                C("g11", f"mlp_sgd0.1_s{sd}", seed=sd, optimizer="sgd", lr=1e-1, **MLP),
                C("g11", f"cnn_c32b2_L1_s{sd}", seed=sd, model="cnn", L=1, model_kw=dict(channels=32, blocks=2)),
                C("g11", f"mlp_planes_s{sd}", seed=sd, model="mlp", L=1, model_kw=dict(hidden=(512, 512), planes=True))]
    return out

# ---- edit after the sweeps: best architecture found (used by g10 and the final run)
BEST = dict(model="cnn", L=2, model_kw=dict(channels=32, blocks=4), optimizer="adam", lr=1e-2, batch_size=256)   # set lr from g6b
# BEST = dict(model="cnn", L=2, model_kw=dict(channels=64, blocks=4), optimizer="adam", lr=1e-2, batch_size=256)   # set lr from g6b
# BEST = dict(model="cnn", L=2, model_kw=dict(channels=128, blocks=8), optimizer="adam", lr=3e-3, batch_size=256)     # (Safe & Fast) - ~2.3M parameters (~9 MB)
# BEST_256 = dict(model="cnn", L=2, model_kw=dict(channels=256, blocks=6), optimizer="adam", lr=1e-3, batch_size=256) # (Right below the limit) - ~7.1M parameters (~28 MB)

def g10():  # augmentation (random symmetry) + all-data on the best model, more data
    k = dict(frac=1.0, epochs=15, patience=4, **BEST)
    return [C("g10", "best_base", **k), C("g10", "best_aug", aug=True, **k),
            C("g10", "best_all", train_mode="all", **k), C("g10", "best_all_aug", train_mode="all", aug=True, **k)]

def final(epochs, extra=(), name="final", **over):
    """Retrain best config on train+dev (+self-play) for a FIXED number of epochs, evaluate once on test."""
    cfg = C("final", name, frac=1.0, train_on_dev=True, eval_test=True, epochs=epochs, patience=999,
            extra=list(extra), **{**BEST, **over})
    return [cfg]

GROUPS = dict(g0=g0, g1=g1, g2=g2, g3=g3, g4=g4, g5=g5, g6=g6, g6b=g6b, g7=g7, g8=g8, g9=g9, g10=g10, g11=g11)
ORDER = ["g0", "g1", "g2", "g3", "g4", "g5", "g6", "g6b", "g7", "g8", "g9", "g11", "g10"]


def run(*names):
    for n in names:
        for cfg in GROUPS[n]():
            if cfg["exp_id"] in done_ids():
                print("skip (done):", cfg["exp_id"]); continue
            train_one(cfg)


if __name__ == "__main__":
    run(*(sys.argv[1:] or ORDER))