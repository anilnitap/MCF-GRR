import torch
import yaml
from model.gnn import GNNEncoder
from model.ppo import PPOAgent, PPOTrainer

with open("config.yaml") as f:
    config = yaml.safe_load(f)

num_nodes = 10
state_dim = config["state_dim"]
action_dim = config["action_dim"]

node_features = torch.rand(num_nodes, state_dim)
adj_matrix = torch.eye(num_nodes)

gnn = GNNEncoder(state_dim, config["hidden_dim"])
ppo = PPOAgent(config["hidden_dim"], action_dim)
trainer = PPOTrainer(ppo, lr=config["learning_rate"])

for episode in range(config["episodes"]):
    embeddings = gnn(node_features, adj_matrix)
    actions = ppo(embeddings)
    reward = torch.rand_like(actions)
    loss = trainer.update(embeddings, actions, reward)

    if episode % 50 == 0:
        print(f"Episode {episode}, Loss: {loss:.4f}")
