"""Avaliação por torneio com rotação de assentos e adversários."""
import math
import statistics
import torch
from ..environment.game import Tournament
from ..agents.baselines import RandomAgent, PassiveAgent, AggressiveAgent, RuleBasedAgent
from .agent import GenomeAgent


def opponents(seed, generation=0, champion=None, device="cpu"):
    pool = [RandomAgent(seed), PassiveAgent(), AggressiveAgent(), RuleBasedAgent()]
    if champion is not None:
        pool.append(GenomeAgent(champion, device))
    first = generation % len(pool)
    return pool[first], pool[(first+1+(generation//len(pool))) % len(pool)]


def play(model, config, seed, seat, pair, device="cpu", optimizer=None, entropy=0.01):
    torch.manual_seed(seed)
    agent = GenomeAgent(model, device, training=optimizer is not None)
    policies = [None]*3
    policies[seat] = agent.act
    policies[(seat+1)%3], policies[(seat+2)%3] = pair[0].act, pair[1].act
    game = Tournament(config, seed)
    while not game.finished and not game.max_hands_reached:
        game.play_hand(policies)
    if not game.finished:
        raise RuntimeError("Torneio excedeu max_hands; aumente o limite antes de avaliar.")
    result = game.result()
    payout = result["payout_fractions"][seat]
    roi = 3*payout-1
    loss = agent.update(optimizer, roi, entropy) if optimizer is not None else None
    return {"seed":seed, "seat":seat, "place":result["places"].index(seat)+1,
            "roi":roi, "chip_delta":result["chips"][seat]-config.starting_stack,
            "payout":payout, "hands":game.hands, "opponents":"/".join(type(p).__name__ for p in pair),
            "loss":loss}


def metrics(rows, risk=0.5):
    if not rows:
        raise ValueError("Avaliação vazia")
    values = [r["roi"] for r in rows]
    mean = statistics.mean(values)
    se = statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else 0.0
    def grouped(key, field):
        groups = {}
        for r in rows:
            groups.setdefault(str(r[key]), []).append(r[field])
        return {k:statistics.mean(v) for k,v in groups.items()}
    return {"games":len(rows), "roi":mean, "roi_se":se, "fitness":mean-risk*se,
            "chip_ev":statistics.mean(r["chip_delta"] for r in rows),
            "prize_ev":statistics.mean(r["payout"] for r in rows),
            "place_rates":{str(p):sum(r["place"]==p for r in rows)/len(rows) for p in (1,2,3)},
            "roi_by_seat":grouped("seat","roi"), "roi_by_opponents":grouped("opponents","roi")}
