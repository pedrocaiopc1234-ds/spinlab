"""Conservative all-in preflop call filter based on opponent push ranges."""
from __future__ import annotations

import random

from ..environment.action_space import ActionKind
from ..environment.cards import rank_hand


def _in_push_range(cards, stack_bb):
    r1,r2=sorted((c%13+2 for c in cards),reverse=True)
    suited=cards[0]//13==cards[1]//13
    pair=r1==r2
    if stack_bb<=5:
        return pair or r1==14 or (suited and r1>=13 and r2>=7) or (r1==13 and r2>=9) or (suited and r1==12 and r2>=9) or (r1==12 and r2>=10) or (suited and r1==11 and r2>=9) or (suited and r1==10 and r2>=9)
    if stack_bb<=10:
        return pair or (suited and r1==14) or (r1==14 and r2>=8) or (suited and r1==13 and r2>=9) or (r1==13 and r2==12) or (suited and r1==12 and r2>=10) or (suited and r1==11 and r2>=10)
    if stack_bb<=18:
        return (pair and r1>=5) or (suited and r1==14 and r2>=5) or (r1==14 and r2>=10) or (suited and r1==13 and r2==12)
    return (pair and r1>=7) or (suited and r1==14 and r2>=8) or (r1==14 and r2>=10) or (suited and r1==13 and r2==12)


def _equity_vs_push_range(obs, rng, samples=96):
    hero=tuple(obs["hole"]); board=tuple(obs["board"])
    shove_seat=obs.get("all_in_opponent_seat")
    live_seats=list(obs.get("opponent_active_seats",()))
    if shove_seat not in live_seats:
        return 0.0
    stack_bb=max(1.0,float(obs.get("all_in_effective_stack_bb",10)))
    known=set(hero)|set(board)
    range_hands=[(a,b) for a in range(52) for b in range(a+1,52)
                 if a not in known and b not in known and _in_push_range((a,b),stack_bb)]
    if not range_hands:
        return 0.0
    other_seats=[seat for seat in live_seats if seat!=shove_seat]
    score=0.0
    for _ in range(max(16,samples)):
        shove_hand=rng.choice(range_hands)
        blocked=known|set(shove_hand)
        deck=[c for c in range(52) if c not in blocked]
        rng.shuffle(deck)
        opponents=[shove_hand]
        cursor=0
        for _seat in other_seats:
            opponents.append((deck[cursor],deck[cursor+1])); cursor+=2
        final_board=board+tuple(deck[cursor:cursor+5-len(board)])
        hero_rank=rank_hand(hero+final_board)
        opp_ranks=[rank_hand(cards+final_board) for cards in opponents]
        best=max([hero_rank,*opp_ranks])
        if hero_rank==best:
            score+=1.0/(1+sum(rank==best for rank in opp_ranks))
    return score/max(16,samples)


def forced_preflop_fold(obs, legal, rng=None, margin=0.04):
    """Return a fold when a preflop shove call is below range-adjusted pot odds."""
    if not obs.get("facing_all_in") or obs.get("street")!="preflop":
        return None
    fold=next((action for action in legal if action.kind==ActionKind.FOLD),None)
    if fold is None:
        return None
    call=next((action for action in legal if action.kind==ActionKind.CALL),None)
    can_continue=call is not None or any(action.kind in (ActionKind.RAISE,ActionKind.ALL_IN) for action in legal)
    if not can_continue:
        return None
    equity=_equity_vs_push_range(obs,rng or random.Random(),samples=96)
    pot_odds=obs["to_call"]/max(1,obs["pot"]+obs["to_call"])
    active_opponents=len(obs.get("opponent_active_seats",()))
    required=pot_odds+margin+(0.025 if active_opponents>1 else 0.0)
    return fold if equity<required else None
