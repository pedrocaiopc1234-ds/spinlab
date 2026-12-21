"""Seleção, cruzamento e mutação de genomas."""
from dataclasses import fields, replace
from .genome import CHOICES, Genome, repair


def select(population, rng, tournament_size=3):
    """Seleciona pelo fitness entre indivíduos com atributo score."""
    return max(rng.sample(population, min(len(population), max(1,tournament_size))), key=lambda i:i.score)


def crossover(a: Genome, b: Genome, rng):
    return repair(Genome(**{f.name: rng.choice((getattr(a,f.name),getattr(b,f.name))) for f in fields(a)}))


def mutate(genome: Genome, rng, rate=0.15):
    if not 0 <= rate <= 1:
        raise ValueError("A taxa de mutação deve estar entre 0 e 1")
    changes = {}
    for name, choices in CHOICES.items():
        if rng.random() < rate:
            changes[name] = rng.choice([v for v in choices if v != getattr(genome,name)])
    return repair(replace(genome, **changes))
