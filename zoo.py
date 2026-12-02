"""All architectures. Contract with game.py: forward((B,L,8,8) float) -> (B,64) probabilities,
attribute len_inpout_seq = L, TorchScript-compatible. Each model also has logits()."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

NETWORKS_MODULE = "networks_00000"   # <- change if you renamed your networks file


def to_planes(x):
    """(B,L,8,8) in {-1,0,1} -> (B,L,3,8,8): [my discs, opponent discs, empty]."""
    return torch.stack([(x == 1).float(), (x == -1).float(), (x == 0).float()], dim=2)


def _norm(c, bn):
    return nn.BatchNorm2d(c) if bn else nn.Identity()


class MLPNet(nn.Module):
    def __init__(self, L=1, hidden=(256, 256), dropout=0.1, bn=False, planes=False):
        super().__init__()
        self.len_inpout_seq = L
        self.planes = planes
        d, layers = L * 64 * (3 if planes else 1), []
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if bn: layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0: layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, 64))
        self.net = nn.Sequential(*layers)

    def logits(self, x):
        if self.planes:
            x = to_planes(x)
        return self.net(x.flatten(1))

    def forward(self, x):
        return F.softmax(self.logits(x), dim=-1)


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


class CNNNet(nn.Module):
    """Residual CNN, history boards stacked as input channels (3 planes each)."""
    def __init__(self, L=1, channels=32, blocks=3, bn=True, dropout=0.0):
        super().__init__()
        self.len_inpout_seq = L
        self.stem = nn.Sequential(nn.Conv2d(3 * L, channels, 3, padding=1, bias=not bn),
                                  _norm(channels, bn), nn.ReLU())
        self.blocks = nn.ModuleList([ResBlock(channels, bn) for _ in range(blocks)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Conv2d(channels, 1, 1)

    def logits(self, x):
        h = self.stem(to_planes(x).flatten(1, 2))
        for b in self.blocks:
            h = b(h)
        return self.head(self.drop(h)).flatten(1)

    def forward(self, x):
        return F.softmax(self.logits(x), dim=-1)


class LSTMNet(nn.Module):
    def __init__(self, L=5, hidden=128, layers=1, dropout=0.1, planes=False):
        super().__init__()
        self.len_inpout_seq = L
        self.planes = planes
        self.lstm = nn.LSTM(64 * (3 if planes else 1), hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 64)

    def logits(self, x):
        if self.planes:
            x = to_planes(x).flatten(2)
        else:
            x = x.flatten(2)
        out, hc = self.lstm(x)
        return self.out(self.drop(out[:, -1]))

    def forward(self, x):
        return F.softmax(self.logits(x), dim=-1)


class CNNLSTMNet(nn.Module):
    """Shared CNN encoder per board -> LSTM over the L boards -> 64 logits."""
    def __init__(self, L=3, channels=16, blocks=1, emb=128, hidden=128, bn=True, dropout=0.1):
        super().__init__()
        self.len_inpout_seq = L
        enc = [nn.Conv2d(3, channels, 3, padding=1, bias=not bn), _norm(channels, bn), nn.ReLU()]
        enc += [ResBlock(channels, bn) for _ in range(blocks)]
        enc += [nn.Flatten(), nn.Linear(channels * 64, emb), nn.ReLU()]
        self.enc = nn.Sequential(*enc)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 64)

    def logits(self, x):
        B = x.shape[0]
        L = x.shape[1]
        h = self.enc(to_planes(x).flatten(0, 1)).reshape(B, L, -1)
        out, hc = self.lstm(h)
        return self.out(self.drop(out[:, -1]))

    def forward(self, x):
        return F.softmax(self.logits(x), dim=-1)


class AttnBlock(nn.Module):
    def __init__(self, d, heads, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.scale = float((d // heads) ** -0.5)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, mlp_ratio * d), nn.Linear(mlp_ratio * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).reshape(B, T, 3, self.heads, C // self.heads)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        att = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(y))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))


class TransformerNet(nn.Module):
    """64 cells = 64 tokens (features: 3 planes x L boards) + learned positions; one logit per token."""
    def __init__(self, L=1, d=64, heads=4, layers=2, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.len_inpout_seq = L
        self.embed = nn.Linear(3 * L, d)
        self.pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([AttnBlock(d, heads, mlp_ratio, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def logits(self, x):
        B = x.shape[0]
        p = to_planes(x).permute(0, 3, 4, 1, 2).reshape(B, 64, -1)
        h = self.drop(self.embed(p) + self.pos)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln(h)).squeeze(-1)

    def forward(self, x):
        return F.softmax(self.logits(x), dim=-1)


class ResNetTrunc(nn.Module):
    """ImageNet-pretrained ResNet18 (torchvision) stages kept at 8x8 resolution (stride set to 1),
    new 3x3 stem for our input planes, new 1x1 policy head. Everything is fine-tuned."""
    def __init__(self, L=1, pretrained=True, stages=2):
        super().__init__()
        import torchvision
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.len_inpout_seq = L
        self.stem = nn.Sequential(nn.Conv2d(3 * L, 64, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(64), nn.ReLU())
        mods, ch = [r.layer1], 64
        for i, layer in enumerate([r.layer2, r.layer3][:stages - 1]):
            layer[0].conv1.stride = (1, 1)
            layer[0].downsample[0].stride = (1, 1)
            mods.append(layer); ch = 128 * (2 ** i)
        self.trunk = nn.Sequential(*mods)
        self.head = nn.Conv2d(ch, 1, 1)

    def logits(self, x):
        return self.head(self.trunk(self.stem(to_planes(x).flatten(1, 2)))).flatten(1)

    def forward(self, x):
        return F.softmax(self.logits(x), dim=-1)


MODELS = {"mlp": MLPNet, "cnn": CNNNet, "lstm": LSTMNet, "cnnlstm": CNNLSTMNet,
          "transformer": TransformerNet, "resnet": ResNetTrunc}


def build_model(name, L, **kw):
    if name.startswith("baseline"):          # the provided classes, untouched
        import importlib
        nets = importlib.import_module(NETWORKS_MODULE)
        conf = {"board_size": 8, "path_save": "save_models", "earlyStopping": 20,
                "len_inpout_seq": L, "LSTM_conf": {"hidden_dim": kw.get("hidden", 128)}}
        return nets.MLP(conf) if name == "baseline_mlp" else nets.LSTMs(conf)
    return MODELS[name](L=L, **kw)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
