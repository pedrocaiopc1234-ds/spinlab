from ..models.network import ActorCritic, torch
from ..models.encoder import encode_observation, action_index, ACTION_SIZE
from .preflop import forced_preflop_fold

def policy_actions(obs,legal):
    """Keep every legal action, while retaining the app's deep-stack shove aversion."""
    from ..environment.action_space import ActionKind
    bb=max(1,obs.get("big_blind_amount",1))
    effective_bb=obs.get("effective_stack_bb",obs.get("effective_stack",0)/bb)
    spr=obs.get("effective_stack",0)/max(1,obs.get("pot",0))
    allow_shove=effective_bb<=10 or (obs.get("street")!="preflop" and spr<=1.5)
    if allow_shove:
        return legal
    own_bet=obs["current_bet"]-obs["to_call"]
    full_stack_target=own_bet+obs["stack"]
    permitted=[a for a in legal if not (
        (a.kind==ActionKind.ALL_IN and a.amount>obs["current_bet"]) or
        (a.kind in (ActionKind.BET,ActionKind.RAISE) and a.amount>=full_stack_target))]
    return permitted or legal

class NeuralAgent:
    def __init__(self,model,device="cpu",deterministic=False): self.model=model; self.device=device; self.deterministic=deterministic; self.last=None; self.trajectory=[]
    def act(self,obs,legal):
        import torch
        x=torch.tensor(encode_observation(obs),dtype=torch.float32,device=self.device).unsqueeze(0)
        # Map each concrete action to semantic class, then mask only classes present.
        permitted=policy_actions(obs,legal)
        idx=[action_index(a,legal) for a in permitted]
        mask=torch.zeros((1,ACTION_SIZE),dtype=torch.bool,device=self.device)
        for j in idx: mask[0,j]=True
        with torch.no_grad():
            logits,value=self.model(x,mask); dist=torch.distributions.Categorical(logits=logits)
            a=dist.probs.argmax(-1) if self.deterministic else dist.sample()
        chosen=int(a.item()); original=next((j for j,k in enumerate(idx) if k==chosen),0)
        self.last_action_probability=float(dist.probs[0,chosen].item())
        self.last=(x.detach().cpu(),mask.detach().cpu(),a.detach().cpu(),dist.log_prob(a).detach().cpu(),value.detach().cpu())
        self.trajectory.append(self.last)
        return permitted[original]

class SearchNeuralAgent(NeuralAgent):
    """One-sample-per-action decision search using only information-set cards."""
    def on_search_decision(self,hand,actor,observation,legal,context,policies):
        import random
        from ..training.cfr import SampledCFRTrainer
        from .baselines import RuleBasedAgent
        protective_fold=forced_preflop_fold(observation,legal,random.Random(random.randrange(2**31)))
        if protective_fold is not None:
            self._search_action=protective_fold
            self.last_action_probability=1.0
            return
        # Search rollouts must never call GUI wrappers: those wrappers enqueue
        # visual events and wait for acknowledgements (or a human response).
        quiet=[]
        for policy in policies:
            agent=getattr(policy,"__self__",None) or getattr(policy,"agent",None)
            if agent is not None and hasattr(agent,"act"):
                quiet.append(getattr(agent,"simulation_act",agent.act))
            else:
                quiet.append(RuleBasedAgent().act)
        actions=policy_actions(observation,legal)
        indices=[action_index(a,legal) for a in actions]
        x=torch.tensor(encode_observation(observation),dtype=torch.float32,device=self.device).unsqueeze(0)
        mask=torch.zeros((1,ACTION_SIZE),dtype=torch.bool,device=self.device)
        for idx in indices: mask[0,idx]=True
        with torch.no_grad():
            logits,_=self.model(x,mask); prior=torch.softmax(logits,-1)[0]
        seed=random.randrange(2**31)
        base=SampledCFRTrainer._icm([p.stack+p.committed for p in hand.players],hand.tournament_payouts)[actor]
        values=[]
        for action in actions:
            stacks=hand.rollout_action(quiet,actor,action,context,chance_seed=seed)
            utility=SampledCFRTrainer._icm(stacks,hand.tournament_payouts)[actor]
            values.append((utility-base)*100.0)
        scale=max(1.0,max(values)-min(values))
        scores=[float(prior[idx].item())+0.35*(v-min(values))/scale for idx,v in zip(indices,values)]
        total=sum(scores) or 1.0
        scores=[v/total for v in scores]
        chosen=max(range(len(actions)),key=lambda i:scores[i]) if self.deterministic else random.choices(range(len(actions)),weights=scores,k=1)[0]
        self._search_action=actions[chosen]
        self.last_action_probability=scores[chosen]

    def act(self,obs,legal):
        action=getattr(self,"_search_action",None)
        if action in legal:
            self._search_action=None
            return action
        return super().act(obs,legal)

    def simulation_act(self,obs,legal):
        """Use the neural policy inside cloned hands, without GUI search hooks."""
        self._search_action=None
        return super().act(obs,legal)
