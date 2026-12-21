"""Genomas estruturados e restrições do espaço de arquiteturas."""
from dataclasses import asdict, dataclass, replace
import json
import random

CHOICES = {
    "dimension": (48, 64, 96, 128, 192),
    "layers": (1, 2, 3, 4, 5),
    "heads": (1, 2, 4, 8),
    "ff_multiplier": (2, 3, 4),
    "dropout": (0.0, 0.05, 0.1, 0.2, 0.3),
    "pooling": ("cls", "mean", "attention"),
    "card_embedding": ("sum", "project"),
    "position_encoding": ("learned", "sinusoidal"),
    "norm_first": (True, False),
    "activation": ("gelu", "relu"),
    "policy_layers": (1, 2, 3),
    "value_layers": (1, 2, 3),
    "history_steps": (4, 8, 16),
}


@dataclass(frozen=True)
class Genome:
    dimension: int = 64
    layers: int = 2
    heads: int = 4
    ff_multiplier: int = 4
    dropout: float = 0.1
    pooling: str = "cls"
    card_embedding: str = "sum"
    position_encoding: str = "learned"
    norm_first: bool = True
    activation: str = "gelu"
    policy_layers: int = 1
    value_layers: int = 1
    history_steps: int = 16

    def validate(self):
        for name, value in asdict(self).items():
            if value not in CHOICES[name]:
                raise ValueError(f"Gene inválido: {name}={value}")
        if self.dimension % self.heads:
            raise ValueError("A dimensão deve ser divisível pelo número de heads")
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        return cls(**values).validate()

    @property
    def fingerprint(self):
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def random(cls, rng: random.Random):
        return repair(cls(**{k: rng.choice(v) for k, v in CHOICES.items()}))


def repair(genome):
    """Ajusta apenas a compatibilidade entre dimensão e heads."""
    if genome.dimension % genome.heads:
        valid = [h for h in CHOICES["heads"] if genome.dimension % h == 0]
        genome = replace(genome, heads=min(valid, key=lambda h: abs(h-genome.heads)))
    return genome.validate()
