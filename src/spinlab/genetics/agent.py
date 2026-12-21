"""Agente da política evolutiva e treinamento por gradiente de política."""
import torch
from torch.distributions import Categorical
from ..models.encoder import encode_observation, action_index, ACTION_SIZE


class GenomeAgent:
    def __init__(self, model, device="cpu", training=False):
        self.model, self.device, self.training = model, device, training
        self.trajectory = []

    def act(self, obs, legal):
        groups = {}
        for action in legal:
            groups.setdefault(action_index(action, legal), action)
        mask = torch.zeros((1, ACTION_SIZE), dtype=torch.bool, device=self.device)
        mask[0, list(groups)] = True
        x = torch.tensor([encode_observation(obs)], dtype=torch.float32, device=self.device)
        # Guardamos entradas, não grafos, durante a simulação.
        with torch.no_grad():
            logits, _ = self.model(x, mask)
            choice = int(Categorical(logits=logits).sample().item())
        if self.training:
            self.trajectory.append((x.cpu(), mask.cpu(), choice))
        return groups[choice]

    def update(self, optimizer, reward, entropy_weight=0.01):
        """REINFORCE com baseline de valor e retorno terminal do torneio."""
        if not self.trajectory:
            return None
        x = torch.cat([row[0] for row in self.trajectory]).to(self.device)
        mask = torch.cat([row[1] for row in self.trajectory]).to(self.device)
        actions = torch.tensor([row[2] for row in self.trajectory], device=self.device)
        self.model.train()
        logits, value = self.model(x, mask)
        distribution = Categorical(logits=logits)
        advantage = torch.full_like(value, float(reward)) - value.detach()
        policy_loss = -(distribution.log_prob(actions)*advantage).mean()
        value_loss = (value-float(reward)).square().mean()
        loss = policy_loss + 0.5*value_loss - entropy_weight*distribution.entropy().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()
        self.trajectory.clear()
        self.model.eval()
        return float(loss.detach().cpu())
