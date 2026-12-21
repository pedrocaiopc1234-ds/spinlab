"""Fixed-size public/private observation encoder (no opponent hole cards)."""
from ..environment.cards import card_name

HISTORY_STEPS=16
HISTORY_DIM=16
OBS_SIZE=156+HISTORY_STEPS*HISTORY_DIM
ACTION_SIZE=16
ROLE_INDEX={"BTN":0,"SB":1,"BB":2,"BTN/SB":3,"UTG":4,"HJ":5,"CO":6}

def encode_observation(obs):
    x=[0.0]*OBS_SIZE
    for c in obs["hole"]: x[c]=1.0
    for c in obs["board"]: x[52+c]=1.0
    # Normalized seat order is BTN=0, SB=.5, BB=1 in 3-max and BTN/SB=0, BB=1 heads-up.
    scalar=[obs["position"], float(obs["button"]), obs["stack"]/1000,
            max(obs["opponent_stacks"] or (0,))/1000, min(obs["opponent_stacks"] or (0,))/1000,
            obs["effective_stack"]/1000, obs["pot"]/1500, obs["current_bet"]/1000,
            obs["to_call"]/1000, obs["min_raise"]/1000, obs["players_remaining"]/3,
            obs["active_players"]/3, ("preflop","flop","turn","river").index(obs["street"])/3]
    x[104:117]=scalar
    for j,v in enumerate(obs["street_bets"][:3]): x[117+j]=v/1000
    for j,v in enumerate(obs["committed"][:3]): x[120+j]=v/1500
    role=ROLE_INDEX.get(obs.get("position_name"))
    if role is not None: x[123+role]=1.0
    x[130]=float(obs.get("small_blind",False))
    x[131]=float(obs.get("big_blind",False))
    x[132]=obs.get("table_size",3)/3
    to_call=obs.get("to_call",0)
    pot=obs.get("pot",0)
    x[133]=to_call/max(1,pot+to_call)  # pot odds
    x[134]=min(20,obs.get("effective_stack",0)/max(1,pot))/20  # normalized SPR
    bb=max(1,obs.get("big_blind_amount",1))
    x[135]=obs.get("small_blind_amount",0)/1000
    x[136]=obs.get("big_blind_amount",0)/1000
    x[137]=obs.get("ante",0)/1000
    x[138]=min(100,obs.get("effective_stack_bb",0))/100
    x[139]=min(100,obs.get("stack",0)/bb)/100
    x[140]=min(100,max(obs.get("opponent_stacks",(0,)) or (0,))/bb)/100
    x[141]=min(100,min(obs.get("opponent_stacks",(0,)) or (0,))/bb)/100
    # Recent public decisions, oldest to newest. Actor is relative to observer.
    streets=("preflop","flop","turn","river")
    history=obs.get("action_history",())[-HISTORY_STEPS:]
    offset=156+(HISTORY_STEPS-len(history))*HISTORY_DIM
    for event in history:
        relative=(event["player"]-obs.get("observer",0))%3
        x[offset+relative]=1.0
        kind=event.get("kind",0)
        x[offset+3+min(5,max(0,int(kind)))]=1.0
        street=event.get("street","preflop")
        x[offset+9+streets.index(street)]=1.0
        bb=max(1,obs.get("big_blind_amount",1))
        x[offset+13]=min(20,event.get("paid",0)/bb)/20
        x[offset+14]=min(100,event.get("pot",0)/bb)/100
        x[offset+15]=min(100,event.get("stack_after",0)/bb)/100
        offset+=HISTORY_DIM
    return x

def action_index(action, legal):
    # Semantic category plus coarse size bucket, compacted to 16 stable classes.
    from ..environment.action_space import ActionKind
    base={ActionKind.FOLD:0,ActionKind.CHECK:1,ActionKind.CALL:2,ActionKind.BET:3,ActionKind.RAISE:7,ActionKind.ALL_IN:11}[action.kind]
    if action.kind in (ActionKind.BET,ActionKind.RAISE):
        base += min(3, max(0, next((i for i,a in enumerate([x for x in legal if x.kind==action.kind]) if a==action),0)))
    return min(15,base)
