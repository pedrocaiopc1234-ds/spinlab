"""Neural policy that uses sampled CFR regrets for visited information states."""
from __future__ import annotations

import torch

from ..models.encoder import ACTION_SIZE, action_index, encode_observation
from .neural_agent import policy_actions
from .preflop import forced_preflop_fold


class CFRNeuralAgent:
    def __init__(self, model, solver, device="cpu", deterministic=False):
        self.model=model
        self.solver=solver
        self.device=device
        self.deterministic=deterministic

    def on_cfr_decision(self,hand,actor,observation,legal,context,policies):
        self.solver.observe_decision(hand,actor,observation,legal,context,policies)

    def act(self,observation,legal):
        protective_fold=forced_preflop_fold(observation,legal)
        if protective_fold is not None:
            self.last_action_probability=1.0
            return protective_fold
        actions=policy_actions(observation,legal)
        indices=[action_index(action,legal) for action in actions]
        strategy=self.solver.strategy_for(observation,legal,actions)
        if strategy is None:
            x=torch.tensor(encode_observation(observation),dtype=torch.float32,device=self.device).unsqueeze(0)
            mask=torch.zeros((1,ACTION_SIZE),dtype=torch.bool,device=self.device)
            for idx in indices: mask[0,idx]=True
            with torch.no_grad():
                logits,_=self.model(x,mask)
                class_probs=torch.softmax(logits,-1)[0]
            strategy=torch.stack([class_probs[idx] for idx in indices])
            strategy=strategy/strategy.sum().clamp_min(1e-8)
        if self.deterministic:
            selected=int(strategy.argmax().item())
        else:
            selected=int(torch.multinomial(strategy,1).item())
        self.last_action_probability=float(strategy[selected].item())
        return actions[selected]
