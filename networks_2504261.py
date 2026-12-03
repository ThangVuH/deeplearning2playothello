import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import classification_report
from tqdm import tqdm


def to_planes(x):
    """(B,L,8,8) -> (B,L,3,8,8)."""
    return torch.stack([
        (x == 1).float(),
        (x == -1).float(),
        (x == 0).float()
    ], dim=2)


def _norm(c, bn):
    return nn.BatchNorm2d(c) if bn else nn.Identity()


class ResBlock(nn.Module):
    def __init__(self, c, bn=True):
        super().__init__()

        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=not bn)
        self.b1 = _norm(c, bn)

        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=not bn)
        self.b2 = _norm(c, bn)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(x + h)


class CNN(nn.Module):
    """
    Residual CNN for Othello.

    Compatible with the reference game interface.
    """

    def __init__(self, conf):
        super(CNN, self).__init__()

        self.board_size = conf["board_size"]
        self.path_save = conf["path_save"] + "_CNN/"
        self.earlyStopping = conf["earlyStopping"]
        self.len_inpout_seq = conf["len_inpout_seq"]

        kw = conf.get("model_kw", {})

        channels = kw.get("channels", 32)
        blocks = kw.get("blocks", 4)
        bn = kw.get("bn", True)
        dropout = kw.get("dropout", 0.0)

        self.stem = nn.Sequential(
            nn.Conv2d(
                3 * self.len_inpout_seq,
                channels,
                3,
                padding=1,
                bias=not bn
            ),
            _norm(channels, bn),
            nn.ReLU()
        )

        self.blocks = nn.ModuleList([
            ResBlock(channels, bn)
            for _ in range(blocks)
        ])

        self.drop = nn.Dropout(dropout)
        self.head = nn.Conv2d(channels, 1, 1)

    def logits(self, x):
        h = self.stem(to_planes(x).flatten(1, 2))

        for block in self.blocks:
            h = block(h)

        return self.head(self.drop(h)).flatten(1)

    def forward(self, seq):
        return F.softmax(self.logits(seq), dim=-1)

    def train_all(self, train, dev, num_epoch, device, optimizer):

        os.makedirs(self.path_save, exist_ok=True)

        best_dev = 0.0
        notchange = 0
        best_state_dict = None
        best_epoch = 0

        for epoch in range(1, num_epoch + 1):

            self.train()
            loss_batch = 0.0
            nb_batch = 0

            for batch, labels, _ in tqdm(train):

                batch = batch.float().to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                outputs = self(batch)
                loss = F.cross_entropy(
                    outputs.clamp_min(1e-9).log(),
                    labels.argmax(dim=-1)
                )

                loss.backward()
                optimizer.step()

                loss_batch += loss.item()
                nb_batch += 1

            print(
                f"Epoch {epoch}/{num_epoch} - "
                f"loss = {loss_batch / max(nb_batch, 1):.5f}"
            )

            self.eval()

            train_rep = self.evaluate(train, device)
            dev_rep = self.evaluate(dev, device)

            acc_train = train_rep["weighted avg"]["recall"]
            acc_dev = dev_rep["weighted avg"]["recall"]

            print(
                f"Train: {100*acc_train:.2f}% | "
                f"Dev: {100*acc_dev:.2f}%"
            )

            if acc_dev > best_dev:
                best_dev = acc_dev
                best_epoch = epoch
                notchange = 0

                best_state_dict = {
                    k: v.detach().clone()
                    for k, v in self.state_dict().items()
                }

                torch.jit.script(self).save(
                    self.path_save + f"model_{epoch}.pt"
                )

            else:
                notchange += 1

                if notchange > self.earlyStopping:
                    break

            print(
                f"Best DEV epoch {best_epoch}: "
                f"{100*best_dev:.3f}%"
            )

        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)

        self.eval()

        return best_epoch

    @torch.no_grad()
    def evaluate(self, test_loader, device):

        all_predicts = []
        all_targets = []

        self.eval()

        for data, target, _ in tqdm(test_loader):

            data = data.float().to(device)

            output = self(data)

            predicted = output.argmax(dim=-1).cpu().numpy()
            target = target.argmax(dim=-1).cpu().numpy()

            all_predicts.extend(predicted.tolist())
            all_targets.extend(target.tolist())

        return classification_report(
            all_targets,
            all_predicts,
            zero_division=1,
            digits=4,
            output_dict=True
        )
