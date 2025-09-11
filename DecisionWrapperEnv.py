import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO
import os

import torch

def load_specialists(specialists_path="specialists", algorithm="ppo"):
    """
    Load all trained specialist models from the specialists directory.
    Returns a dict mapping specialist names to loaded models.
    """
    specialists = {}

    # Expected specialist naming: specialists/scorecard_component.zip
    scorecards = ['down', 'up', 'free', 'choose']
    components = ['maxmin', 'lower', 'upper']

    for scorecard in scorecards:
        for component in components:
            model_path = f"models/{specialists_path}/{scorecard}_{component}_{algorithm}.zip"

            if os.path.exists(model_path):
                try:
                    # Load the specialist model
                    model = MaskablePPO.load(model_path)
                    specialist_key = f"specialists/{scorecard}_{component}"
                    specialists[specialist_key] = model
                    print(f"Loaded specialist: {specialist_key}")
                except Exception as e:
                    print(f"Failed to load {model_path}: {e}")
            else:
                print(f"Model not found: {model_path}")

    print(f"Successfully loaded {len(specialists)}/{len(scorecards)*len(components)} specialists")
    return specialists

def load_decision_model(specialists_path="specialists"):
    """
    Load the trained decision model.
    """
    decision_model_path = f"models/{specialists_path}/decision_model.zip"
    if os.path.exists(decision_model_path):
        try:
            decision_model = PPO.load(decision_model_path)
            print(f"Loaded decision model from {decision_model_path}")
            return decision_model
        except Exception as e:
            print(f"Failed to load decision model {decision_model_path}: {e}")
            return None
    else:
        print(f"Decision model not found at {decision_model_path}")
        return None

class DecisionWrapperEnv(gym.ActionWrapper):
    """
    Action wrapper that uses a decision model to select which specialist agent to use.
    The decision model chooses a specialist, then that specialist makes the actual game action.
    """

    def __init__(self, env, specialists_path="specialists",  algorithm="ppo"):
        super().__init__(env)
        self.specialists = load_specialists(specialists_path, algorithm=algorithm)

        # Decision action space: choose which specialist (0 to num_specialists-1)
        self.action_space = spaces.Discrete(len(self.specialists))

        # Keep original observation space for decision making
        self.observation_space = env.observation_space

        # Track current specialist for observation space switching
        self.current_specialist_idx = None
        self.specialist_names = list(self.specialists.keys())

        print(f"Loaded {len(self.specialists)} specialists: {self.specialist_names}")
    def action(self, decision_action):
        """
        Convert decision action to actual game action.
        If using decision model, decision_action is ignored and model makes the choice.
        Otherwise, decision_action specifies which specialist to use.
        """
        # Get the selected specialist
        specialist_name = self.specialist_names[decision_action]
        specialist_model = self.specialists[specialist_name]

        # Parse specialist name to get scorecard and component
        # Format: "specialists/scorecard_component" -> ['scorecard', 'component']
        parts = specialist_name.replace('specialists/', '').split('_')
        scorecard = parts[0]
        component = parts[1]

        # Switch observation space to match the specialist
        if hasattr(self.env, 'switch_mode'):
            self.env.switch_mode('custom', scorecard=scorecard, component=component)
        else:
            raise NotImplementedError("Environment does not support mode switching.")

        # Get current observation (will be in specialist's format after switching)
        obs = self.env._get_obs()  # Get raw observation
        action_masks = self.unwrapped.action_masks()

        # Let specialist make the prediction
        actual_action, _ = specialist_model.predict(obs, deterministic=True, action_masks=action_masks)

        # Switch back to original observation space
        if hasattr(self.env, 'switch_mode'):
            self.env.switch_mode('original')
        else:
            raise NotImplementedError("Environment does not support mode switching.")

        return actual_action

    def step(self, decision_action):
        """
        Take a step with the decision action.
        The decision action selects which specialist to use (or is ignored if using decision model).
        """
        # Convert decision to actual action
        actual_action = self.action(decision_action)

        # Take the actual step in the environment
        obs, reward, terminated, truncated, info = self.env.step(actual_action)

        # Add decision info to info dict
        specialist_name = self.specialist_names[decision_action]
        info['selected_specialist'] = specialist_name
        info['decision_action'] = decision_action

        return obs, reward, terminated, truncated, info

    def get_all_specialists_predictions(self):

        predictions = {}
        for name, model in self.specialists.items():

            #switch to specialist mode
            parts = name.replace('specialists/', '').split('_')
            scorecard = parts[0]
            component = parts[1]
            if hasattr(self.env, 'switch_mode'):
                self.env.switch_mode('custom', scorecard=scorecard, component=component)
            else:
                raise NotImplementedError("Environment does not support mode switching.")

            obs = self.env._get_obs()  # Get raw observation
            action_masks = self.unwrapped.action_masks()

            with torch.no_grad():
                action, _ = model.predict(obs, deterministic=True, action_masks=action_masks)
            predictions[name] = action

        #switch back to original observation space
        if hasattr(self.env, 'switch_mode'):
            self.env.switch_mode('original')
        else:
            raise NotImplementedError("Environment does not support mode switching.")

        return predictions

    def reset(self, **kwargs):
        """Reset the environment."""
        return self.env.reset(**kwargs)

    def get_specialist_info(self):
        """Get information about available specialists."""
        return {
            'num_specialists': len(self.specialists),
            'specialist_names': self.specialist_names,
            'action_space': self.action_space,
        }
