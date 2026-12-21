"""Monte Carlo equity opponent with pot-odds calls and equity-sized bets."""
from __future__ import annotations

import random

from ..environment.action_space import Action, ActionKind
from ..environment.cards import rank_hand


class EquityAgent:
    """Estimates showdown equity against random live ranges.

    When checked to, it bets approximately ``equity * pot`` chips, subject to
    stack and minimum-raise rules. Facing a bet, it compares equity with pot
    odds before folding/calling, and raises only with very high equity.
    """
    def __init__(self, seed=None, samples=64):
        self.rng = random.Random(seed)
        self.samples = max(8, int(samples))
        self.last_equity = 0.0
        self.last_action_probability = 1.0

    def estimate_equity(self, obs):
        known = set(obs["hole"]) | set(obs["board"])
        deck = [card for card in range(52) if card not in known]
        live = obs.get("opponent_active")
        opponents = sum(bool(x) for x in live) if live is not None else max(1, obs.get("active_players", 2)-1)
        opponents = max(1, opponents)
        need = opponents*2 + (5-len(obs["board"]))
        if need > len(deck):
            return 0.5
        score = 0.0
        hero = tuple(obs["hole"])
        board = tuple(obs["board"])
        for _ in range(self.samples):
            draw = self.rng.sample(deck, need)
            cursor = opponents*2
            final_board = board + tuple(draw[cursor:])
            hero_rank = rank_hand(hero+final_board)
            ranks=[]
            for j in range(opponents):
                holes=tuple(draw[j*2:j*2+2])
                ranks.append(rank_hand(holes+final_board))
            best=max([hero_rank,*ranks])
            if hero_rank==best:
                score += 1.0/(1+sum(r==best for r in ranks))
        return score/self.samples

    @staticmethod
    def _find(legal, kind):
        return next((action for action in legal if action.kind==kind),None)

    def act(self, obs, legal):
        equity=self.estimate_equity(obs)
        self.last_equity=equity
        to_call=obs["to_call"]
        if to_call>0:
            odds=to_call/max(1,obs["pot"]+to_call)
            if equity+0.01 < odds:
                fold=self._find(legal,ActionKind.FOLD)
                if fold: return fold
            can_raise=any(action.kind==ActionKind.RAISE or
                          (action.kind==ActionKind.ALL_IN and action.amount>obs["current_bet"])
                          for action in legal)
            if equity>=0.78 and can_raise:
                max_to=obs["street_bets"][obs.get("observer",0)]+obs["stack"]
                raise_size=max(obs["min_raise"],round((obs["pot"]+to_call)*equity))
                target=min(max_to,obs["current_bet"]+raise_size)
                if target>obs["current_bet"] and target<=max_to:
                    candidate=Action(ActionKind.RAISE,target)
                    if candidate in legal or raise_size>=obs["min_raise"] or target==max_to:
                        return candidate
            call=self._find(legal,ActionKind.CALL)
            if call: return call
            check=self._find(legal,ActionKind.CHECK)
            if check: return check
            return legal[0]

        check=self._find(legal,ActionKind.CHECK)
        if equity<0.55 or obs["stack"]<=0:
            if check: return check
        min_raise=max(1,obs["min_raise"])
        wager=min(obs["stack"],max(min_raise,round(obs["pot"]*equity)))
        if equity>=0.55 and wager>0 and any(action.kind==ActionKind.BET for action in legal):
            target=obs["street_bets"][obs.get("observer",0)]+wager
            candidate=Action(ActionKind.BET,target)
            if candidate in legal or wager>=min_raise or wager==obs["stack"]:
                return candidate
        if check: return check
        return legal[0]
