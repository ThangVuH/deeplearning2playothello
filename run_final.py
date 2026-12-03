from sweeps import final, C, BEST
from run_experiment import train_one

# main model: train+dev, fixed 15 epochs (its best epoch was 14 of 15), tested once
for c in final(epochs=200, name="traindev", train_mode="all", aug=True):
    train_one(c)

# optional (+14 min): same config WITHOUT dev, to show what adding dev buys on the same test split
train_one(C("final", "dev_only", frac=1.0, eval_test=True, epochs=15, patience=4,
            train_mode="all", aug=True, **BEST))