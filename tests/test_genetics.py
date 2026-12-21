import random
from dataclasses import replace
import torch
import pytest
from spinlab.genetics.genome import Genome
from spinlab.genetics.model import GenomeTransformer
from spinlab.genetics.operators import crossover, mutate, select
from spinlab.genetics.evolution import build, save, restore
from spinlab.genetics.agent import GenomeAgent
from spinlab.genetics.evaluation import metrics, play, opponents
from spinlab.environment.game import TournamentConfig


def test_genomes_and_operators():
    rng = random.Random(42)
    with pytest.raises(ValueError):
        replace(Genome(), dimension=48, heads=7).validate()
    for _ in range(100):
        a, b = Genome.random(rng), Genome.random(rng)
        mutate(crossover(a,b,rng),rng,0.8).validate()
        assert Genome.from_dict(a.to_dict()) == a


@pytest.mark.parametrize("pool", ["cls", "mean", "attention"])
def test_model_mask_and_training(pool):
    torch.set_num_threads(1)
    g = replace(Genome(), pooling=pool, card_embedding="project", position_encoding="sinusoidal")
    model = GenomeTransformer(g)
    mask = torch.zeros(2,16,dtype=torch.bool)
    mask[:, 2] = True
    logits, value = model(torch.zeros(2,412),mask)
    assert logits.shape == (2,16) and value.shape == (2,)
    assert torch.all(logits.argmax(1)==2)
    (value.square().mean()-logits[:,2].mean()).backward()


def test_checkpoint_transfer_and_selection(tmp_path):
    torch.set_num_threads(1)
    parent = build(Genome(),"cpu")
    child = build(Genome(),"cpu",parent)
    assert child.transfer
    child.score = 1
    parent.score = 0
    rng = random.Random(9)
    assert select([parent,child],rng,2) is child
    path = tmp_path/"population.pt"
    save(path,1,[child],rng,{})
    generation, pop, _, _ = restore(path,"cpu")
    assert generation == 1 and pop[0].genome == child.genome
    assert all(torch.equal(v,pop[0].model.state_dict()[k]) for k,v in child.model.state_dict().items())


def test_weight_update_and_evaluation():
    torch.set_num_threads(1)
    model = GenomeTransformer(replace(Genome(), layers=1))
    cfg = TournamentConfig(starting_stack=30, blind_schedule=((0,5,10),), hands_per_level=2)
    before = model.policy[0].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.001)
    row = play(model,cfg,9,0,opponents(9),optimizer=optimizer)
    assert row["loss"] is not None
    assert not torch.equal(before,model.policy[0].weight)
    assert metrics([row])["games"] == 1
