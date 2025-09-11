from AlphaZero import JambSimulator, AlphaZeroParallel, ResNet
import torch
import argparse
from sb3_contrib import MaskablePPO
import torch.nn as nn

class PPOWrapper(nn.Module):
    def __init__(self, sb3_model):
        super().__init__()
        # Grab the trained policy (an nn.Module itself)
        self.policy = sb3_model.policy  

    def forward(self, obs: torch.Tensor):
        """
        Forward pass through the actor and critic.
        Returns:
            policy_logits: raw action scores (before softmax/distribution)
            value: estimated state value
        """

        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        # Extract features (shared backbone)
        features = self.policy.extract_features(obs)

        # Run through actor/critic MLP heads
        latent_pi, latent_vf = self.policy.mlp_extractor(features)
        policy_logits = self.policy.action_net(latent_pi)
        value = self.policy.value_net(latent_vf)

        return policy_logits, value

def train_alphazero(normalize, model_name, ppo_args, resnet_args, args):
    jamb_simulator = JambSimulator(normalize=normalize)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    if model_name == 'PPO':
        ppo_model = MaskablePPO.load(ppo_args['model_path'], device=device)
        model = PPOWrapper(ppo_model)
        model.to(device)
    else:
        model = ResNet(179, resnet_args['num_resBlocks'], resnet_args['num_hidden'], device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    alphaZero = AlphaZeroParallel(model, optimizer, jamb_simulator, device, args)
    alphaZero.learn(name=model_name+args['name'])

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Train AlphaZero for Jamb')
    parser.add_argument('--model', type=str, choices=['PPO', 'ResNet'], default='PPO', help='Model type to use')
    parser.add_argument('--name', type=str, default='model', help='Model name')
    parser.add_argument('--normalize' , type=bool, default=False, help='Normalize final score')
    parser.add_argument('--C', type=float, default=1000, help='Exploration constant')
    parser.add_argument('--num_searches', type=int, default=300, help='Number of searches per move')
    parser.add_argument('--num_iter', type=int, default=20, help='Number of training iterations')
    parser.add_argument('--num_parallel_games', type=int, default=5, help='Number of parallel games')
    parser.add_argument('--num_games_iter', type=int, default=20, help='Number of total games per iteration')
    parser.add_argument('--num_epochs', type=int, default=10, help='Number of epochs per iteration')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for training')
    parser.add_argument('--temperature', type=float, default=1.25, help='Temperature for action selection')
    parser.add_argument('--dirichlet_epsilon', type=float, default=0.25, help='Dirichlet epsilon')
    parser.add_argument('--dirichlet_alpha', type=float, default=0.3, help='Dirichlet alpha')
    parser.add_argument('--ppo_model_path', type=str, default='models/normalPPO.zip', help='Path to the pre-trained PPO model')
    parser.add_argument('--resnet_num_resBlocks', type=int, default=5, help='Number of residual blocks in ResNet')
    parser.add_argument('--resnet_num_hidden', type=int, default=256, help='Number of hidden units in ResNet')

    parsed_args = parser.parse_args()

    # Update args dictionary with parsed values
    args = {
        'C': parsed_args.C,
        'num_searches': parsed_args.num_searches,
        'num_iterations': parsed_args.num_iter,
        'num_parallel_games': parsed_args.num_parallel_games,
        'num_selfPlay_iterations': parsed_args.num_games_iter,
        'num_epochs': parsed_args.num_epochs,
        'batch_size': parsed_args.batch_size,
        'temperature': parsed_args.temperature,
        'dirichlet_epsilon': parsed_args.dirichlet_epsilon,
        'dirichlet_alpha': parsed_args.dirichlet_alpha,
        'name': parsed_args.name    
    }

    resnet_args = {
        'num_resBlocks': parsed_args.resnet_num_resBlocks,
        'num_hidden': parsed_args.resnet_num_hidden
    }

    ppo_args = {
        'model_path': parsed_args.ppo_model_path
    }

    train_alphazero(parsed_args.normalize, parsed_args.model, ppo_args, resnet_args, args)