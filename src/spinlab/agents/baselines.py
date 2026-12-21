import random
from ..environment.action_space import ActionKind

class RandomAgent:
    def __init__(self,seed=None): self.rng=random.Random(seed)
    def act(self,obs,legal): return self.rng.choice(legal)

class PassiveAgent:
    def __init__(self,seed=None): pass
    def act(self,obs,legal):
        for kind in (ActionKind.CHECK,ActionKind.CALL,ActionKind.FOLD):
            found=next((a for a in legal if a.kind==kind),None)
            if found: return found
        return legal[0]

class AggressiveAgent:
    def __init__(self,seed=None): pass
    def act(self,obs,legal):
        return next((a for k in (ActionKind.ALL_IN,ActionKind.RAISE,ActionKind.BET) for a in legal if a.kind==k),
                    next((a for a in legal if a.kind in (ActionKind.CALL,ActionKind.CHECK)),legal[0]))

class RuleBasedAgent:
    """Intentionally simple strength heuristic; not a strategic poker solver."""
    def __init__(self,seed=None): pass
    def act(self,obs,legal):
        hole=obs["hole"]; ranks=sorted((c%13+2 for c in hole),reverse=True)
        strength=(ranks[0]+ranks[1])/28 + .12*(ranks[0]==ranks[1]) + .04*(hole[0]//13==hole[1]//13)
        if obs["board"]: strength=max(strength,.28+min(.5,(obs["pot"] and obs["to_call"]==0)*.08))
        to_call=obs["to_call"]; stack=max(1,obs["stack"])
        if strength>.78 and to_call<stack*.6:
            return next((a for a in legal if a.kind in (ActionKind.RAISE,ActionKind.BET,ActionKind.ALL_IN)),next((a for a in legal if a.kind in (ActionKind.CALL,ActionKind.CHECK)),legal[0]))
        if to_call and strength < .39 and to_call>obs["pot"]*.2: return next((a for a in legal if a.kind==ActionKind.FOLD),legal[0])
        return next((a for a in legal if a.kind in (ActionKind.CALL,ActionKind.CHECK)),legal[0])
