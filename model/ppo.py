import torch
import torch.nn as nn
import torch.optim as optim

class PPOAgent(nn.Module):
    def __init__(self, input_dim, action_dim):
        super(PPOAgent, self).__init__()
        self.policy = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.policy(x)


class PPOTrainer:
    def __init__(self, model, lr=0.0003):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr)

    def update(self, states, actions, rewards):
        probs = self.model(states)
        loss = -torch.mean(torch.log(probs) * rewards)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
