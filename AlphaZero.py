from game.Jamb import Jamb
import numpy as np
import torch
import random
import torch.nn as nn
import torch.nn.functional as F
import tqdm

# Define min and max scores for normalization, as AlphaZero algorihm expects values from -1,1
# We could ignore this, but then the C parameter should be adjusted so we still explore other trees
MIN_SCORE = 300
MAX_SCORE = 1500


# THis is different than the env, as we dont go from state to state, but as for alphazero we need a funcction that takes state,action and returns next state
class JambSimulator:

    def __init__(self, normalize=False):
        self.jamb = Jamb()
        self.action_size = 52
        self.normalize = normalize

    def get_initial_state(self):
        self.jamb.reset() 
        return self.jamb.state()

    def get_next_state(self, state, action):
        next_state , score = self.jamb.act(state, action)
        return next_state

    def get_valid_actions(self, state):
        self.jamb.set_game_state(state)
        return np.array(self.jamb.valid_actions()).astype(np.int8)

    def check_terminal(self, state, action):
        next_state , score = self.jamb.act(state, action)
        return self.jamb.check_if_done(next_state)
     
    def get_value_and_terminated(self, state, action):
        if self.jamb.check_if_done(state):
            score = self.jamb.total_score(state)
            if self.normalize:
                score = (2 * (score - MIN_SCORE) / (MAX_SCORE - MIN_SCORE) - 1)
            return score, True

        return 0, False

    def get_encoded_state(self, state, device = 'cpu'):
        enc_state = self.jamb.encode_state2(state)
        tensor_state = torch.tensor(enc_state, dtype=torch.float32, device=device)

        return tensor_state

    def get_encoded_states(self, states, device = 'cpu'):
        tensor_states = []

        for state in states:
            enc_states = self.jamb.encode_state2(state)
            tensor_states.append(torch.tensor(enc_states, dtype=torch.float32, device=device))

        #convert to tensors
        tensor_states = torch.stack(tensor_states, dim=0)

        return tensor_states

#Similar to ResNet as this was used in AlphaZero, but for Jamb in my opinion the convolutions are not needed
class ResNet(nn.Module):
    def __init__(self, input_size, num_resBlocks, num_hidden, device):
        super().__init__()

        self.input_size = input_size

        self.device = device
        self.startBlock = nn.Sequential(
            nn.Linear(self.input_size, num_hidden),
            nn.ReLU()
        )
        
        self.backBone = nn.ModuleList(
            [ResBlock(num_hidden) for i in range(num_resBlocks)]
        )

        self.policyHead = nn.Sequential(
            nn.Linear(num_hidden, num_hidden),
            nn.ReLU(),
            nn.Linear(num_hidden, 52)  # 52 actions
        )

        self.valueHead = nn.Sequential(
            nn.Linear(num_hidden, num_hidden),
            nn.ReLU(),
            nn.Linear(num_hidden, 1),
        )

        self.to(device)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)

        x = x.to(self.device)

        x = self.startBlock(x)
        for resBlock in self.backBone:
            x = resBlock(x)

        policy = self.policyHead(x)
        value = self.valueHead(x)

        return policy, value
        
class ResBlock(nn.Module):
    def __init__(self, num_hidden):
        super().__init__()
        self.linear1 = nn.Linear(num_hidden, num_hidden)
        self.linear2 = nn.Linear(num_hidden, num_hidden)
        
    def forward(self, x):
        residual = x
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        x += residual
        x = F.relu(x)
        return x

class Node:
    def __init__(self, jamb, args, state, parent=None, action_taken=None, prior=None, visit_count=0):
        self.jamb = jamb
        self.args = args
        self.state = state
        self.parent = parent
        self.action_taken = action_taken
        self.prior = prior
        self.visit_count = visit_count
    
        self.children = []

        self.value_sum = 0

    def is_fully_expanded(self):
        return len(self.children) > 0
    
    def select(self):
        best_child = None
        best_ucb = -np.inf

        for child in self.children:
            usb = self.get_usb(child)
            if usb > best_ucb:
                best_ucb = usb
                best_child = child

        return best_child
    
    def get_usb(self, child):
        if child.visit_count == 0:
            q_value = 0
        else:
            q_value = child.value_sum / child.visit_count
        ucb = q_value + child.prior * np.sqrt(self.visit_count) / (1 + child.visit_count) * self.args['C']
        return ucb

    def expand(self, policy):
        for action, prob in enumerate(policy):
            if prob > 0:
                child_state = self.state.copy()
                child_state = self.jamb.get_next_state(child_state, action)

                child = Node(self.jamb, self.args, child_state, parent=self, action_taken=action, prior=prob)
                self.children.append(child)

        return self.children

    def backpropagate(self, value):
        self.visit_count += 1
        self.value_sum += value

        if self.parent is not None:
            self.parent.backpropagate(value)

class MCTSParallel:
    def __init__(self, game, args, model, device):
        self.game = game
        self.args = args
        self.model = model
        self.device = device

    @torch.no_grad()
    def search(self, states, spGames):

        encoded_states = self.game.get_encoded_states(states, device=self.device)
        policy, _ = self.model(encoded_states)
        policy = torch.softmax(policy, axis=1).cpu().numpy()
        # random noise na zacetku
        policy = (1 - self.args['dirichlet_epsilon']) * policy + self.args['dirichlet_epsilon'] \
            * np.random.dirichlet([self.args['dirichlet_alpha']] * self.game.action_size, size=policy.shape[0]) 

        for i, spg in enumerate(spGames):
            spg_policy = policy[i]
            valid_actions = self.game.get_valid_actions(states[i])
            spg_policy *= valid_actions
            spg_policy /= spg_policy.sum()

            spg.root = Node(self.game, self.args, states[i], visit_count=1)
            spg.root.expand(spg_policy)

        for _ in range(self.args['num_searches']):
            for spg in spGames:
                spg.node = None
                node = spg.root

                while node.is_fully_expanded():
                    node = node.select()

                value, is_terminal = self.game.get_value_and_terminated(node.state, node.action_taken)  

                if is_terminal:
                    node.backpropagate(value)
                else:
                    spg.node = node

            expandable_spGames = [idx for idx in range(len(spGames)) if spGames[idx].node is not None]

            if len(expandable_spGames) > 0:
                states = np.stack([spGames[idx].node.state for idx in expandable_spGames])

                encoded_states = self.game.get_encoded_states(states, device=self.device)
                policies, values = self.model(encoded_states)
                policies = torch.softmax(policies, axis=1).cpu().numpy()
                values = values.cpu().numpy() 

            for i, idx in enumerate(expandable_spGames):
                spg_policy = policies[i]
                spg_value = values[i]

                valid_actions = self.game.get_valid_actions(spGames[idx].node.state)
                spg_policy *= valid_actions
                spg_policy /= spg_policy.sum()

                spGames[idx].node.expand(spg_policy)

                spGames[idx].node.backpropagate(spg_value)

class JambPlayer:
    def __init__(self, model, device='cpu', use_search=False, num_searches=50):
        self.device = device
        self.use_search = use_search
        self.num_searches = num_searches

        # Load the model
        self.model = model

        # Initialize game
        self.jamb_simulator = JambSimulator()
        self.mcts = MCTSParallel(self.jamb_simulator, {'C': 2, 'num_searches': self.num_searches, 'dirichlet_epsilon': 0.25, 'dirichlet_alpha': 0.3}, self.model) if self.use_search else None

    def print_state(self, state):
        # Print current state details
        print("Current State:")
        print("Scorecards:")
        for i in range(4):
            print(state['scorecards'][i])
        print("Dice:", state.get('dice_count', 'Not available'))
        print("Roll number:", state.get('roll_number', 'Not available'))

        valid_actions = self.jamb_simulator.get_valid_actions(state)
        print("Valid Actions:", valid_actions)

        print("-" * 50)

    def play_game(self, verbose=False):
        state = self.jamb_simulator.get_initial_state()
        
        while True:
            if verbose:
                self.print_state(state)

            # Get action
            if self.use_search:
                action_probs = self.mcts.search(state)

                valid_actions = self.jamb_simulator.get_valid_actions(state)
                action_probs *= valid_actions
                action_probs /= action_probs.sum()

                action = np.argmax(action_probs)  # Choose best action
            else:
                encoded_state = self.jamb_simulator.get_encoded_state(state, self.device)
                with torch.no_grad():
                    policy, _ = self.model(encoded_state)
                    policy = torch.softmax(policy, axis=1).squeeze(0).cpu().numpy()

                    valid_actions = self.jamb_simulator.get_valid_actions(state)
                    policy *= valid_actions
                    policy /= policy.sum()

                action = np.argmax(policy)  # Choose best action

            if verbose:
                print(f"Chosen action: {self.jamb_simulator.jamb.transform_action(action)}")

            # Take action
            state = self.jamb_simulator.get_next_state(state, action)

            # Check if terminal
            _, is_terminal = self.jamb_simulator.get_value_and_terminated(state, action)
            if is_terminal:
                if verbose:
                    self.print_state(state)
                score = self.jamb_simulator.jamb.total_score(state)
                
                if verbose:
                    print(f"Game over! Final score: {score}")
                return score

from tqdm import tqdm

def evaluate_model(model, device, use_search=False, num_searches=50, num_games=100, verbose=False):
    """
    Evaluate the model's performance by playing multiple games.
    
    Args:
        model_path (str): Path to the saved model.
        device (torch.device): Device to run the model on.
        use_search (bool): Whether to use MCTS search.
        num_searches (int): Number of MCTS searches if use_search is True.
        num_games (int): Number of games to play for evaluation.
        verbose (bool): Whether to print game details (set to False for faster evaluation).
    
    Returns:
        tuple: (average_score, best_score)
    """
    player = JambPlayer(model, device, use_search, num_searches)
    
    scores = []
    for _ in tqdm(range(num_games), desc="Evaluating"):
        score = player.play_game(verbose=verbose)
        scores.append(score)
    
    avg_score = np.mean(scores)
    best_score = np.max(scores)
    min_score = np.min(scores)
    std_score = np.std(scores)

    print(f"Average Score: {avg_score}, Best Score: {best_score}, Min Score: {min_score}, Std Dev: {std_score}")



class AlphaZeroParallel:
    def __init__(self, model, optimizer, game, device, args):
        self.model = model
        self.optimizer = optimizer
        self.game = game
        self.args = args
        self.device = device
        self.mcts = MCTSParallel(game, args, model, device)

    def selfPlay(self):
        return_memory = []
        spGames = [SPG(self.game) for _ in range(self.args['num_parallel_games'])]

        while len(spGames) > 0:
            states = np.stack([spg.state for spg in spGames])   

            self.mcts.search(states, spGames)
            
            for i in range(len(spGames))[::-1]:
                spg = spGames[i]

                action_probs = np.zeros(self.game.action_size)
                for child in spg.root.children:
                    action_probs[child.action_taken] = child.visit_count
                action_probs /= np.sum(action_probs)

                spg.memory.append((spg.root.state, action_probs))

                temperature_action_probs = action_probs ** (1 / self.args['temperature'])
                action = np.random.choice(len(action_probs), p=temperature_action_probs / np.sum(temperature_action_probs))

                spg.state = self.game.get_next_state(spg.state, action)

                value, is_terminal = self.game.get_value_and_terminated(spg.state, action)

                if is_terminal:
                    for hist_state, hist_action_probs in spg.memory:
                        return_memory.append((self.game.get_encoded_state(hist_state), hist_action_probs, value))
                    del spGames[i]
        return return_memory

    def train(self, memory):
        random.shuffle(memory)
        
        for batchIdx in range(0, len(memory), self.args['batch_size']):
            sample = memory[batchIdx:min(batchIdx + self.args['batch_size'], len(memory)-1)]
            states, policy_targets, value_targets = zip(*sample)

            policy_targets, value_targets = np.array(policy_targets), np.array(value_targets)

            enc_states = torch.stack([state.clone().detach().float() for state in states]).to(self.device)
            value_targets = torch.tensor(value_targets, dtype=torch.float32, device=self.device)

            out_policy, out_value = self.model(enc_states)

            #cross entropy
            policy_log_probs = F.log_softmax(out_policy, dim=1)
            policy_targets = torch.tensor(policy_targets, dtype=torch.float32, device=self.device)
            policy_loss = -(policy_targets * policy_log_probs).sum(dim=1).mean()

            value_loss = F.mse_loss(out_value.squeeze(-1), value_targets)
            loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def learn(self, save_path='models/', name='model'):

        evaluate_model(self.model, self.device, use_search=False, num_searches=0, num_games=100)

        for iteration in range(self.args['num_iterations']):
            memory = []

            self.model.eval()
            for selfPlay_iteration in tqdm(range(self.args['num_selfPlay_iterations'] // self.args['num_parallel_games'])):
                memory += self.selfPlay()

            self.model.train()
            for epoch in range(self.args['num_epochs']):   
                self.train(memory)

            print("Iteration:", iteration)
            evaluate_model(self.model, self.device, use_search=False, num_searches=0, num_games=100)

            #create directory if it doesnt exist
            import os
            if not os.path.exists(save_path + f'/' + name + f'/'):
                os.makedirs(save_path + f'/' + name + f'/'  )

            torch.save(self.model.state_dict(), f'{save_path}/{name}/model_{iteration}.pt')

class SPG:
    def __init__(self, game):
        self.state = game.get_initial_state()
        self.memory = []
        self.root = None
        self.node = None