"""Tournament and hand engine. Chips are integer units; observations are private."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import random
import copy
from .cards import rank_hand, card_name
from .action_space import Action, ActionKind, legal_actions
from .positions import seat_positions

STREETS = ("preflop", "flop", "turn", "river")

@dataclass
class TournamentConfig:
    players: int = 3
    starting_stack: int = 500
    small_blind: int = 5
    big_blind: int = 10
    ante: int = 0
    blind_schedule: tuple[tuple[int, int, int], ...] = ((0,5,10),(10,10,20),(20,15,30),(30,25,50))
    hands_per_level: int = 10
    payouts: tuple[float, ...] = (.7,.3,0.)
    max_hands: int = 500

    def __post_init__(self):
        if self.players != 3: raise ValueError("SpinLab tournaments start with exactly three players")
        if self.starting_stack < 1 or self.big_blind < 1 or self.small_blind < 1: raise ValueError("Stacks and blinds must be positive")
        if len(self.payouts) != 3 or abs(sum(self.payouts)-1)>1e-8: raise ValueError("payouts must contain three fractions summing to 1")

@dataclass
class Player:
    stack: int
    hole: tuple[int,int] = (-1,-1)
    folded: bool = False
    committed: int = 0
    street_bet: int = 0

class HoldemHand:
    """One complete hand, stepping through valid discrete actions."""
    def __init__(self, stacks: list[int], button: int, sb: int, bb: int, ante: int, rng: random.Random, payouts=(.7,.3,0.)):
        self.rng=rng; self.initial=sum(stacks); self.players=[Player(s) for s in stacks]
        self.button=button; self.sb=sb; self.bb=bb; self.ante=ante
        self.tournament_payouts=tuple(payouts)
        self.deck=list(range(52)); rng.shuffle(self.deck); self.cursor=0
        for p in self.players:
            p.hole=(self._draw(),self._draw()) if p.stack>0 else (-1,-1)
        self.board=[]; self.street_index=0; self.current_bet=0; self.min_raise=bb
        self.history=[]; self.actor=-1; self.done=False; self.winners=[]; self.payouts=[0]*len(stacks); self.revealed_holes={}
        self._simulation=False
        self._post()
        alive=[i for i,p in enumerate(self.players) if p.stack+p.committed>0]
        if len(alive)==2:
            # Heads-up: the button/small blind acts first preflop.
            self.actor=self.button
        else:
            # Three-handed: action starts left of the big blind (the button).
            self.actor=self._next(self._blind_positions()[2],alive)

    def _draw(self):
        c=self.deck[self.cursor]; self.cursor+=1; return c
    def _blind_positions(self):
        alive=[i for i,p in enumerate(self.players) if p.stack+p.committed>0]
        if len(alive)==2:
            # Heads-up button posts the small blind; the other live player is big blind.
            return self.button, self.button, self._next(self.button, alive)
        sbp=self._next(self.button,alive); return self.button,sbp,self._next(sbp,alive)
    def _next(self, i, candidates=None):
        candidates=set(candidates if candidates is not None else range(len(self.players)))
        for d in range(1,len(self.players)+1):
            j=(i+d)%len(self.players)
            if j in candidates: return j
        return i
    def _put(self, i, amount):
        paid=min(max(0,amount),self.players[i].stack); p=self.players[i]
        p.stack-=paid; p.committed+=paid; p.street_bet+=paid; return paid
    def _deal_next_street(self):
        self._draw()  # burn one card before each flop, turn, and river
        self.board.extend(self._draw() for _ in range(3 if self.street_index==1 else 1))
    def _post(self):
        _,si,bi=self._blind_positions()
        for i,p in enumerate(self.players):
            if p.stack: self._put(i,self.ante)
        self._put(si,self.sb); self._put(bi,self.bb)
        self.current_bet=max(p.street_bet for p in self.players)
    @property
    def active(self): return [i for i,p in enumerate(self.players) if not p.folded and p.committed+p.stack>0]
    @property
    def pot(self): return sum(p.committed for p in self.players)
    @property
    def street(self): return STREETS[self.street_index]
    def observe(self, i):
        p=self.players[i]; live=self.active
        _,small_blind_seat,big_blind_seat=self._blind_positions()
        dealt=[j for j,player in enumerate(self.players) if player.hole[0]>=0]
        roles=seat_positions(self.button,dealt)
        ordered=list(roles)
        position_index=ordered.index(i)
        position=position_index/max(1,len(ordered)-1)
        history=tuple({"player":e["player"],"kind":e["kind"],"street":e["street"],"paid":e["paid"],"pot":e["pot"],"stack_after":e["stack_after"]} for e in self.history[-16:])
        shove=next((e for e in reversed(self.history) if e["street"]==self.street and e["player"]!=i and
                    e.get("kind")==list(ActionKind).index(ActionKind.ALL_IN) and e.get("stack_after")==0 and
                    e.get("target_bet",0)>e.get("current_bet_before",0) and
                    e.get("target_bet",0)>=self.current_bet),None)
        return {"hole":p.hole,"board":tuple(self.board),"action_history":history,"observer":i,
          "opponent_active":tuple(self.players[j].committed+self.players[j].stack>0 and not self.players[j].folded for j in range(len(self.players)) if j!=i),
          "opponent_active_seats":tuple(j for j in range(len(self.players)) if j!=i and self.players[j].committed+self.players[j].stack>0 and not self.players[j].folded),
          "facing_all_in":shove is not None,"all_in_opponent_seat":None if shove is None else shove["player"],
          "all_in_effective_stack_bb":0.0 if shove is None else shove.get("committed_after",0)/max(1,self.bb),
          "position":position,"position_index":position_index,"table_size":len(ordered),"position_name":roles.get(i,"OUT"),"button":i==self.button,
          "small_blind":i==small_blind_seat,"big_blind":i==big_blind_seat,"small_blind_seat":small_blind_seat,"big_blind_seat":big_blind_seat,
          "stack":p.stack,"opponent_stacks":tuple(self.players[j].stack for j in range(len(self.players)) if j!=i),
          "effective_stack":min([p.stack]+[self.players[j].stack for j in live if j!=i] or [p.stack]),
          "pot":self.pot,"street_bets":tuple(x.street_bet for x in self.players),"committed":tuple(x.committed for x in self.players),
          "players_remaining":sum(x.stack+x.committed>0 for x in self.players),"active_players":len(live),"street":self.street,
          "current_bet":self.current_bet,"to_call":max(0,self.current_bet-p.street_bet),"min_raise":self.min_raise,
          "small_blind_amount":self.sb,"big_blind_amount":self.bb,"ante":self.ante,
          "effective_stack_bb":min([p.stack]+[self.players[j].stack for j in live if j!=i] or [p.stack])/max(1,self.bb),
          "legal_actions":tuple(legal_actions(p.stack,p.street_bet,self.current_bet,self.min_raise,self.pot))}
    def play(self, policies):
        """policies is indexed by player and receives (observation, legal_actions)."""
        while not self.done:
            self._bet_round(policies)
            self._advance_after_betting()
        return self.payouts

    def rollout_action(self, policies, actor, action, context, chance_seed=None):
        """Sample a terminal hand outcome after forcing one action at this node."""
        clone=copy.deepcopy(self)
        clone._simulation=True
        # Resample private opponent cards conditional only on this actor's cards
        # and the public board; never let search exploit hidden live cards.
        rng=random.Random(chance_seed) if chance_seed is not None else random.Random()
        known=set(clone.players[actor].hole)|set(clone.board)
        available=[c for c in range(52) if c not in known]
        rng.shuffle(available); cursor=0
        for j,p in enumerate(clone.players):
            if j!=actor and p.hole[0]>=0:
                p.hole=(available[cursor],available[cursor+1]); cursor+=2
        clone.deck=available[cursor:]; clone.rng=rng; clone.cursor=0
        clone._bet_round(policies,context=context,forced_action=(actor,action))
        while not clone.done:
            clone._advance_after_betting()
            if not clone.done:
                clone._bet_round(policies)
        return [p.stack for p in clone.players]

    def _advance_after_betting(self):
        if self.done:
            return
        if self.street_index==3:
            self._showdown(); return
        self.street_index+=1
        self._deal_next_street()
        for p in self.players: p.street_bet=0
        self.current_bet=0; self.min_raise=self.bb
        able=[i for i in self.active if self.players[i].stack>0]
        if len(able)>1:
            self.actor=self._next(self.button,self.active)
            return
        # No further decisions can occur; complete the board then showdown.
        while len(self.board)<5:
            self.street_index+=1
            self._deal_next_street()
        self._showdown()

    def _bet_round(self, policies, context=None, forced_action=None):
        if context is None:
            able=[i for i in self.active if self.players[i].stack>0]
            pending=set(able); acted_since_full_raise=set(); raise_right={i:True for i in able}
        else:
            pending=set(context["pending"])
            acted_since_full_raise=set(context["acted_since_full_raise"])
            raise_right=dict(context["raise_right"])
        if len(self.active)<2:
            self._award_uncontested(); return
        if not pending:
            # Everyone still in the hand is all-in: run out the board and showdown.
            return
        # preflop actor already set; postflop starts left of button
        if context is not None:
            self.actor=context["actor"]
        elif self.street_index>0:
            self.actor=self._next(self.button,self.active)
        while pending and len(self.active)>1:
            # Skip folded, all-in, and already matched players unless action remains pending.
            if self.actor not in pending:
                self.actor=self._next(self.actor); continue
            i=self.actor; p=self.players[i]
            legal=legal_actions(p.stack,p.street_bet,self.current_bet,self.min_raise,self.pot)
            if not raise_right.get(i,True):
                legal=[a for a in legal if a.kind not in (ActionKind.BET,ActionKind.RAISE)
                       and not (a.kind==ActionKind.ALL_IN and a.amount>self.current_bet)]
            observation=self.observe(i)
            context_now={"pending":tuple(pending),"acted_since_full_raise":tuple(acted_since_full_raise),
                         "raise_right":dict(raise_right),"actor":i}
            policy_object=getattr(policies[i],"__self__",None) or getattr(policies[i],"agent",None)
            hook=getattr(policy_object,"on_cfr_decision",None)
            if hook is not None and not self._simulation:
                hook(self,i,observation,legal,context_now,policies)
            search_hook=getattr(policy_object,"on_search_decision",None)
            if search_hook is not None and not self._simulation:
                search_hook(self,i,observation,legal,context_now,policies)
            if forced_action is not None and i==forced_action[0]:
                action=forced_action[1]
                forced_action=None
            else:
                action=policies[i](observation,legal)
            probability=getattr(policies[i],"last_action_probability",None)
            if probability is None and policy_object is not None:
                probability=getattr(policy_object,"last_action_probability",1.0)
            if probability is None: probability=1.0
            if action not in legal and not self._is_valid_custom_wager(i,action,raise_right.get(i,True)):
                raise ValueError(f"Player {i} selected illegal action {action}; legal={legal}")
            before=self.current_bet; stack_before=p.stack; paid=0
            if action.kind==ActionKind.FOLD: p.folded=True
            elif action.kind in (ActionKind.CALL,ActionKind.BET,ActionKind.RAISE,ActionKind.ALL_IN):
                paid=self._put(i,action.amount-p.street_bet)
                if p.street_bet>before:
                    raise_size=p.street_bet-before
                    self.current_bet=p.street_bet
                    full=raise_size>=self.min_raise
                    if full:
                        self.min_raise=raise_size; pending={j for j,x in enumerate(self.players) if j!=i and not x.folded and x.stack>0}; raise_right={j:True for j in pending}; acted_since_full_raise={i}
                    else:
                        pending.update(j for j,x in enumerate(self.players) if j!=i and not x.folded and x.stack>0 and x.street_bet<self.current_bet)
                        for j in acted_since_full_raise: raise_right[j]=False
            roles=seat_positions(self.button,[j for j,x in enumerate(self.players) if x.hole[0]>=0])
            kind=list(ActionKind).index(action.kind)
            self.history.append({"player":i,"position":roles.get(i,"OUT"),"street":self.street,"action":str(action),"kind":kind,"paid":paid,"pot":self.pot,"stack_before":stack_before,"stack_after":p.stack,"committed_after":p.committed,"current_bet_before":before,"target_bet":p.street_bet,"policy_probability":probability})
            pending.discard(i); acted_since_full_raise.add(i)
            if len(self.active)==1: self._award_uncontested(); return
            pending={j for j in pending if not self.players[j].folded and self.players[j].stack>0}
            if pending: self.actor=self._next(i)
        # If multiple live players remain, matched commitments settle this street.
    def _is_valid_custom_wager(self, i, action, may_raise):
        p=self.players[i]
        to_call=max(0,self.current_bet-p.street_bet)
        if action.kind==ActionKind.BET and to_call==0:
            wager=action.amount-p.street_bet
            return self.min_raise<=wager<=p.stack
        if action.kind==ActionKind.RAISE and self.current_bet>0 and may_raise:
            added=action.amount-p.street_bet
            raise_size=action.amount-self.current_bet
            return (raise_size>0 and added<=p.stack and
                    (raise_size>=self.min_raise or added==p.stack))
        return False
    def _award_uncontested(self):
        winner=self.active[0]; self.players[winner].stack+=self.pot; self.payouts[winner]+=self.pot
        self.winners=[winner]; self.done=True
    def _showdown(self):
        # Split layered pots by contribution cap. If a folded player alone
        # contributed to the highest layer, merge those dead chips downward.
        self.revealed_holes={i:self.players[i].hole for i in self.active}
        levels=sorted({p.committed for p in self.players if p.committed>0}); prev=0
        layers=[]
        for cap in levels:
            contributors=[i for i,p in enumerate(self.players) if p.committed>=cap]
            amount=(cap-prev)*len(contributors); eligible=[i for i in contributors if not self.players[i].folded]
            prev=cap
            if not amount: continue
            if not eligible:
                if layers:
                    old_amount,old_eligible=layers[-1]
                    layers[-1]=(old_amount+amount,old_eligible)
                else:
                    fallback=[i for i,p in enumerate(self.players) if not p.folded and p.stack+p.committed>0]
                    if fallback:
                        layers.append((amount,fallback))
                continue
            layers.append((amount,eligible))
        for amount,eligible in layers:
            scores={i:rank_hand(self.players[i].hole+tuple(self.board)) for i in eligible}
            best=max(scores.values()); winners=[i for i,v in scores.items() if v==best]
            share,odd=divmod(amount,len(winners)); order=sorted(winners,key=lambda i:(i-self.button-1)%len(self.players))
            for n,i in enumerate(order): self.players[i].stack+=share+(n<odd); self.payouts[i]+=share+(n<odd)
            self.winners=list(dict.fromkeys(self.winners+winners))
        self.done=True

@dataclass
class Tournament:
    config: TournamentConfig = field(default_factory=TournamentConfig)
    seed: int | None = None
    def __post_init__(self):
        self.rng=random.Random(self.seed); self.stacks=[self.config.starting_stack]*3
        self.button=-1; self.hands=0; self.history=[]; self.eliminations=[]
    @property
    def finished(self): return sum(s>0 for s in self.stacks)<=1
    @property
    def max_hands_reached(self): return self.hands>=self.config.max_hands and not self.finished
    def current_blinds(self):
        schedule=self.config.blind_schedule
        level=max((i for i,item in enumerate(schedule) if item[0]<=self.hands),default=0)
        start,sb,bb=schedule[level]
        if level==len(schedule)-1 and self.hands>=start:
            extra=(self.hands-start)//max(1,self.config.hands_per_level)
            sb*=2**extra; bb*=2**extra
        return sb,bb
    def play_hand(self, policies):
        if self.finished: raise RuntimeError("Tournament has ended")
        alive=[i for i,s in enumerate(self.stacks) if s>0]
        self.button=self._next_alive(self.button,alive)
        sb,bb=self.current_blinds()
        hand=HoldemHand(self.stacks,self.button,sb,bb,self.config.ante,self.rng,self.config.payouts)
        before=self.stacks[:]; hand.play(policies); self.stacks=[p.stack for p in hand.players]; self.hands+=1
        eliminated=[i for i in alive if self.stacks[i]==0]
        for size in sorted({before[i] for i in eliminated}):
            self.eliminations.append(tuple(i for i in eliminated if before[i]==size))
        row={"hand":self.hands,"button":self.button,"positions":seat_positions(self.button,alive),"blinds":(sb,bb),"stacks_before":before,"stacks_after":self.stacks[:],"actions":hand.history,"board":tuple(card_name(c) for c in hand.board),"board_ids":tuple(hand.board),"winners":hand.winners,"revealed_holes":{i:tuple(card_name(c) for c in cards) for i,cards in hand.revealed_holes.items()},"hole_cards":{i:tuple(card_name(c) for c in player.hole) for i,player in enumerate(hand.players) if player.hole[0]>=0},"pot":hand.pot}
        self.history.append(row); return row
    def _next_alive(self, i, alive):
        for d in range(1,4):
            j=(i+d)%3
            if j in alive: return j
        return alive[0]
    def result(self):
        if self.finished and self.eliminations:
            groups=[tuple(i for i,s in enumerate(self.stacks) if s>0)]+list(reversed(self.eliminations))
            order=[i for group in groups for i in group]
            fractions=[0.0]*3; offset=0
            for group in groups:
                share=sum(self.config.payouts[offset:offset+len(group)])/len(group)
                for seat in group: fractions[seat]=share
                offset+=len(group)
            return {"places":order,"chips":self.stacks[:],"payout_fractions":fractions,"hands":self.hands}
        order=sorted(range(3),key=lambda i:self.stacks[i],reverse=True)
        fractions=[0.0]*3; offset=0
        while offset<3:
            end=offset+1
            while end<3 and self.stacks[order[end]]==self.stacks[order[offset]]: end+=1
            share=sum(self.config.payouts[offset:end])/(end-offset)
            for seat in order[offset:end]: fractions[seat]=share
            offset=end
        return {"places":order,"chips":self.stacks[:],"payout_fractions":fractions,"hands":self.hands}
