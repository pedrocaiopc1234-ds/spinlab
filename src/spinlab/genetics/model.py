"""Construtor dinâmico de Transformers para a observação do SpinLab."""
import math
import torch
from torch import nn
from .genome import Genome
from ..models.encoder import ACTION_SIZE, OBS_SIZE


def mlp(width, output, depth, activation):
    act = nn.GELU if activation == "gelu" else nn.ReLU
    layers = []
    for _ in range(depth - 1):
        layers.extend((nn.Linear(width, width), act()))
    return nn.Sequential(*layers, nn.Linear(width, output))


class GenomeTransformer(nn.Module):
    """Política e valor com tokens de cartas, contexto e decisões anteriores."""

    def __init__(self, genome: Genome):
        super().__init__()
        self.genome = g = genome.validate()
        d = g.dimension
        self.rank = nn.Embedding(13, d)
        self.suit = nn.Embedding(4, d)
        self.zone = nn.Embedding(2, d)
        self.slot = nn.Embedding(7, d)
        self.card_projection = nn.Linear(4*d, d) if g.card_embedding == "project" else None
        self.position = nn.Linear(15, d)
        self.money = nn.Linear(23, d)
        self.table = nn.Linear(31, d)
        self.history = nn.Linear(16, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d)*0.02)
        n = 11 + g.history_steps
        if g.position_encoding == "learned":
            self.positions = nn.Parameter(torch.randn(1, n, d)*0.02)
        else:
            pos = torch.arange(n).unsqueeze(1)
            freq = torch.exp(torch.arange(0, d, 2)*(-math.log(10000.0)/d))
            encoding = torch.zeros(n, d)
            encoding[:, 0::2] = torch.sin(pos*freq)
            encoding[:, 1::2] = torch.cos(pos*freq)
            self.register_buffer("positions", encoding.unsqueeze(0))
        layer = nn.TransformerEncoderLayer(d, g.heads, d*g.ff_multiplier,
            dropout=g.dropout, activation=g.activation, batch_first=True, norm_first=g.norm_first)
        self.encoder = nn.TransformerEncoder(layer, g.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.attention = nn.Linear(d, 1) if g.pooling == "attention" else None
        self.policy = mlp(d, ACTION_SIZE, g.policy_layers, g.activation)
        self.value = mlp(d, 1, g.value_layers, g.activation)

    def forward(self, x, mask=None):
        if x.ndim != 2 or x.shape[-1] != OBS_SIZE:
            raise ValueError(f"Esperado tensor [batch, {OBS_SIZE}]")
        private, board = x[:, :52].topk(2), x[:, 52:104].topk(5)
        ids = torch.cat((private.indices, board.indices), dim=1)
        present = torch.cat((private.values, board.values), dim=1)>0
        zones = torch.tensor([1, 1, 0, 0, 0, 0, 0], device=x.device).expand_as(ids)
        slots = torch.arange(7, device=x.device).expand_as(ids)
        parts = (self.rank(ids%13), self.suit(ids//13), self.zone(zones), self.slot(slots))
        cards = self.card_projection(torch.cat(parts, dim=-1)) if self.card_projection else sum(parts)
        position = torch.cat((x[:, [104,105,114,115,116,130,131,132]], x[:, 123:130]), dim=-1)
        money = torch.cat((x[:, 106:114], x[:, 117:123], x[:, 133:142]), dim=-1)
        table = torch.cat((x[:, 104:123], x[:, 130:142]), dim=-1)
        context = torch.stack((self.position(position), self.money(money), self.table(table)), dim=1)
        hist = x[:, 156:].reshape(-1, 16, 16)[:, -self.genome.history_steps:]
        tokens = torch.cat((self.cls.expand(x.shape[0], -1, -1), cards, context, self.history(hist)), dim=1)
        padding = torch.cat((torch.zeros((x.shape[0],1),dtype=torch.bool,device=x.device), ~present,
            torch.zeros((x.shape[0],3),dtype=torch.bool,device=x.device), hist.abs().sum(-1)==0), dim=1)
        h = self.norm(self.encoder(tokens+self.positions, src_key_padding_mask=padding))
        if self.genome.pooling == "cls":
            pooled = h[:, 0]
        elif self.genome.pooling == "mean":
            pooled = (h*~padding.unsqueeze(-1)).sum(1)/(~padding).sum(1,keepdim=True)
        else:
            weights = self.attention(h).squeeze(-1).masked_fill(padding, -torch.inf).softmax(1)
            pooled = (h*weights.unsqueeze(-1)).sum(1)
        logits = self.policy(pooled)
        if mask is not None:
            if not mask.any(dim=-1).all():
                raise ValueError("Cada observação precisa de uma ação legal")
            logits = logits.masked_fill(~mask.bool(), torch.finfo(logits.dtype).min)
        return logits, self.value(pooled).squeeze(-1)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())
