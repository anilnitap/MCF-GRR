import torch
import torch.nn as nn

class GNNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(GNNEncoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()

    def forward(self, x, adj):
        h = self.relu(self.fc1(x))
        h = torch.matmul(adj, h)
        h = self.relu(self.fc2(h))
        return h
