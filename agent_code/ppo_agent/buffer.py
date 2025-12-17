# agent_code/ppo_agent/buffer.py

import torch


class RolloutBuffer:
    """
    Simple on-policy rollout buffer for PPO (episode-based).

    Stores transitions in order:
      (state, action, log_prob, reward, value, done)

    State is expected to be a torch.Tensor of shape (1, C, H, W)
    """

    def __init__(self):
        self.clear()

    def add(self, state, action, logp, reward, value, done):
        """
        Args:
            state  : torch.Tensor (1, C, H, W)
            action : int
            logp   : float or tensor
            reward : float
            value  : float
            done   : bool
        """
        self.states.append(state)
        self.actions.append(action)
        self.logps.append(logp)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear(self):
        self.states = []
        self.actions = []
        self.logps = []
        self.rewards = []
        self.values = []
        self.dones = []

    def __len__(self):
        return len(self.rewards)

    def as_tensors(self, device):
        """
        Convert stored rollout to tensors (except states, which are already tensors).
        Returns:
            states  : (T, C, H, W)
            actions : (T,)
            logps   : (T,)
            rewards : list (T,)
            values  : list (T,)
            dones   : list (T,)
        """
        states = torch.cat(self.states).to(device)
        actions = torch.tensor(self.actions, device=device, dtype=torch.long)
        logps = torch.tensor(self.logps, device=device, dtype=torch.float32)

        return states, actions, logps, self.rewards, self.values, self.dones
