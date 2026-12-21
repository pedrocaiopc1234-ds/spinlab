"""Sampled counterfactual-regret solver and neural Deep-CFR-style distillation."""
from __future__ import annotations

import copy
import random
from collections import deque

import torch
import torch.nn.functional as F

from ..agents.neural_agent import policy_actions
from ..models.encoder import ACTION_SIZE, action_index, encode_observation


class SampledCFRTrainer:
    """Rollout CFR+: regret-match action values sampled from complete hand continuations."""
    def __init__(self,config,seed=7):
        self.sample_every=max(1,int(config.get("cfr_sample_every",64)))
        self.update_every=max(1,int(config.get("cfr_update_every",128)))
        self.batch_size=max(16,int(config.get("cfr_batch_size",128)))
        self.update_epochs=max(1,int(config.get("cfr_update_epochs",3)))
        self.buffer=deque(maxlen=int(config.get("cfr_buffer_size",20000)))
        self.regrets={}
        self.strategy_sums={}
        self.strategy_weights={}
        self.decision_count=0
        self.iteration=0
        self.pending_updates=0
        self.rng=random.Random(seed)
        self.last_loss=0.0

    @staticmethod
    def info_key(obs,legal):
        return (tuple(obs["hole"]),tuple(obs["board"]),obs.get("position_name"),obs["street"],
                obs["stack"],tuple(obs["opponent_stacks"]),obs["pot"],obs["current_bet"],
                obs["to_call"],obs["min_raise"],tuple(obs["street_bets"]),tuple(obs["committed"]),
                tuple((h["player"],h["kind"],h["street"],h["paid"]) for h in obs.get("action_history",())),
                tuple(action_index(a,legal) for a in legal))

    @staticmethod
    def _icm(stacks,payouts):
        n=len(stacks); result=[0.0]*n
        def walk(remaining,prob,place):
            if not remaining: return
            total=sum(max(0,stacks[i]) for i in remaining)
            for i in remaining:
                chance=(max(0,stacks[i])/total if total else 1/len(remaining))
                result[i]+=prob*chance*payouts[place]
                walk(tuple(j for j in remaining if j!=i),prob*chance,place+1)
        walk(tuple(range(n)),1.0,0)
        return result

    @staticmethod
    def _regret_match(regrets,indices):
        positive=[max(0.0,regrets[i]) for i in indices]
        total=sum(positive)
        if total<=1e-12:
            return {i:1.0/len(indices) for i in indices}
        return {i:v/total for i,v in zip(indices,positive)}

    def strategy_for(self,obs,legal,actions=None):
        actions=policy_actions(obs,legal) if actions is None else actions
        key=self.info_key(obs,legal)
        if key not in self.regrets:
            return None
        indices=[action_index(a,legal) for a in actions]
        class_strategy=self._regret_match(self.regrets[key],sorted(set(indices)))
        weights=[class_strategy[idx] for idx in indices]
        weights=torch.tensor(weights,dtype=torch.float32)
        return weights/weights.sum().clamp_min(1e-8)

    @staticmethod
    def _quiet_policies(policies):
        quiet=[]
        for policy in policies:
            agent=getattr(policy,"__self__",None)
            if agent is None:
                quiet.append(policy)
            elif hasattr(agent,"solver"):
                quiet.append(lambda obs,legal,a=agent:a.act(obs,legal))
            elif hasattr(agent,"act"):
                clone=copy.deepcopy(agent)
                quiet.append(clone.act)
            else:
                quiet.append(policy)
        return quiet

    def observe_decision(self,hand,actor,obs,legal,context,policies):
        self.decision_count+=1
        if self.decision_count%self.sample_every:
            return
        actions=policy_actions(obs,legal)
        if len(actions)<2:
            return
        indices=[action_index(a,legal) for a in actions]
        classes=sorted(set(indices))
        q={idx:[] for idx in classes}
        bb=max(1,obs.get("big_blind_amount",1))
        stacks_before=[p.stack+p.committed for p in hand.players]
        payouts=getattr(hand,"tournament_payouts",(.7,.3,0.))
        base_icm=self._icm(stacks_before,payouts)
        for action,idx in zip(actions,indices):
            quiet=self._quiet_policies(policies)
            terminal_stacks=hand.rollout_action(quiet,actor,action,context,chance_seed=self.rng.randrange(2**31))
            q[idx].append((self._icm(terminal_stacks,payouts)[actor]-base_icm[actor])*100.0)
        action_value={idx:sum(values)/len(values) for idx,values in q.items()}
        key=self.info_key(obs,legal)
        cumulative=self.regrets.setdefault(key,[0.0]*ACTION_SIZE)
        old_strategy=self._regret_match(cumulative,classes)
        state_value=sum(old_strategy[idx]*action_value[idx] for idx in classes)
        reach=1.0
        for event in hand.history:
            player=event["player"]
            if player!=actor:
                reach*=max(0.05,float(event.get("policy_probability",1.0)))
        importance=min(20.0,1.0/max(0.05,reach))
        for idx in classes:
            # CFR+ regret matching: clip cumulative counterfactual regret at zero.
            cumulative[idx]=max(0.0,cumulative[idx]+importance*(action_value[idx]-state_value))
        current=self._regret_match(cumulative,classes)
        self.iteration+=1
        weight=float(self.iteration)  # linear CFR weighting for the average strategy
        sums=self.strategy_sums.setdefault(key,[0.0]*ACTION_SIZE)
        for idx in classes:
            sums[idx]+=weight*current[idx]
        self.strategy_weights[key]=self.strategy_weights.get(key,0.0)+weight
        total=self.strategy_weights[key]
        average=[s/total for s in sums]
        regrets_target=[min(50.0,max(0.0,r))/50.0 for r in cumulative]
        strategy_target=[average[idx] for idx in range(ACTION_SIZE)]
        regret_target=[regrets_target[idx] if idx in classes else 0.0 for idx in range(ACTION_SIZE)]
        mask=[idx in classes for idx in range(ACTION_SIZE)]
        self.buffer.append((encode_observation(obs),mask,strategy_target,regret_target,state_value))
        self.pending_updates+=1

    def maybe_train(self,model,optimizer,device):
        if self.pending_updates<self.update_every or len(self.buffer)<16:
            return None
        self.pending_updates=0
        pool=list(self.buffer)
        batch=self.rng.sample(pool,min(self.batch_size,len(pool)))
        xs=torch.tensor([x[0] for x in batch],dtype=torch.float32,device=device)
        masks=torch.tensor([x[1] for x in batch],dtype=torch.bool,device=device)
        target_strategy=torch.tensor([x[2] for x in batch],dtype=torch.float32,device=device)
        target_regrets=torch.tensor([x[3] for x in batch],dtype=torch.float32,device=device)
        target_values=torch.tensor([x[4] for x in batch],dtype=torch.float32,device=device)
        model.train()
        for _ in range(self.update_epochs):
            logits,values,regrets=model(xs,masks,return_regrets=True)
            policy_loss=-(target_strategy*torch.log_softmax(logits,dim=-1)).sum(-1).mean()
            regret_error=F.smooth_l1_loss(regrets,target_regrets,reduction="none")
            regret_loss=(regret_error*masks.float()).sum()/masks.float().sum().clamp_min(1.0)
            value_loss=F.mse_loss(values,target_values)
            loss=policy_loss+0.5*regret_loss+0.25*value_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
        self.last_loss=float(loss.detach().cpu())
        model.eval()
        return self.last_loss

    def state_dict(self):
        return {"regrets":self.regrets,"strategy_sums":self.strategy_sums,
                "strategy_weights":self.strategy_weights,"decision_count":self.decision_count,
                "iteration":self.iteration}

    def load_state_dict(self,state):
        self.regrets=state.get("regrets",{})
        self.strategy_sums=state.get("strategy_sums",{})
        self.strategy_weights=state.get("strategy_weights",{})
        self.decision_count=state.get("decision_count",0)
        self.iteration=state.get("iteration",0)
