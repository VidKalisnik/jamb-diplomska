#!/usr/bin/env python3
"""
Standalone MaskableDQN Implementation for Jamb Game

This script implements a MaskableDQN agent that can handle action masking
for the Jamb dice game environment. The implementation extends Stable Baselines 3's
DQN algorithm to support invalid action masking during both training and evaluation.

USAGE EXAMPLE:
    from maskable_dqn_standalone import MaskableDQN
    from env2 import JambEnv

    # Clean API - no manual wrapping needed!
    env = JambEnv()
    model = MaskableDQN('MultiInputPolicy', env=env, verbose=1)
    model.learn(total_timesteps=10000)

Features:
- Action masking support for invalid actions
- Compatible with Gymnasium environments
- Exploration-exploitation balance
- Proper numpy array handling for SB3 compatibility
- Automatic environment wrapping (no manual ActionMaskWrapper needed)

Author: Generated from maskableDQN.ipynb
"""

import sys
import os
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.utils import obs_as_tensor
import gymnasium as gym
from gymnasium import spaces
import torch as th

# Add the current directory to sys.path for local imports
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Import the Jamb environment
try:
    from env2 import JambEnv
except ImportError as e:
    print(f"Error importing JambEnv: {e}")
    print("Make sure env2.py is in the same directory as this script")
    sys.exit(1)


class ActionMaskWrapper(gym.Wrapper):
    """
    Wrapper that adds action_mask to the observation space.
    This allows DQN to access action masks for masking invalid actions.
    """

    # Class variable to store the last observation for training
    _last_observation = None

    def __init__(self, env):
        super().__init__(env)

        # Get the original observation space
        original_space = env.observation_space
        print(env)

        # Create new observation space with action_mask added
        if isinstance(original_space, spaces.Dict):
            new_spaces = dict(original_space.spaces)
            # Calculate total actions: 4 scorecards * 13 categories = 52
            total_actions = 4 * 13  # num_scorecards * num_categories
            new_spaces["action_mask"] = spaces.MultiBinary(total_actions)
            self.observation_space = spaces.Dict(new_spaces)
        else:
            # If not Dict, we'll handle it in _get_obs
            self.observation_space = original_space

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        masked_obs = self._add_mask_to_obs(obs)
        ActionMaskWrapper._last_observation = masked_obs  # Store for training
        return masked_obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        masked_obs = self._add_mask_to_obs(obs)
        ActionMaskWrapper._last_observation = masked_obs  # Store for training
        return masked_obs, reward, terminated, truncated, info

    def _add_mask_to_obs(self, obs):
        """Add action mask to observation"""
        if isinstance(obs, dict):
            # Add action mask to dict observation
            new_obs = dict(obs)
            # Find the underlying environment that has action_masks method
            env_with_masks = self._find_env_with_action_masks(self.env)
            if env_with_masks is not None:
                new_obs["action_mask"] = env_with_masks.action_masks()
            else:
                # Fallback: assume all actions valid
                new_obs["action_mask"] = np.ones(self.action_space.n, dtype=bool)
                print("Warning: Could not find environment with action_masks method")
            return new_obs
        else:
            # For non-dict observations, return as-is for now
            return obs
    
    def _find_env_with_action_masks(self, env):
        """Recursively find the underlying environment that has action_masks method"""
        # Check if current environment has action_masks method
        if hasattr(env, 'action_masks') and callable(getattr(env, 'action_masks')):
            return env
        
        # Check if it's a wrapped environment and recursively search
        if hasattr(env, 'env'):
            return self._find_env_with_action_masks(env.env)
        
        # If it's a vectorized environment, check the first underlying env
        if hasattr(env, 'envs') and len(env.envs) > 0:
            return self._find_env_with_action_masks(env.envs[0])
        
        # Could not find environment with action_masks
        return None


class MaskableDQN(DQN):
    """
    Maskable DQN implementation that extends Stable Baselines 3's DQN
    to support action masking for invalid actions.

    This class automatically wraps the provided environment with ActionMaskWrapper
    if it's not already wrapped, making the API cleaner for users.
    """

    def __init__(self, *args, **kwargs):
        # Extract the environment before passing to super().__init__
        env = kwargs.get('env')

        # Check if environment is already wrapped or vectorized
        if env is not None:
            if hasattr(env, 'envs'):  # Vectorized environment
                print("Vectorized environment detected. Checking for ActionMaskWrapper...")
                # Check if the underlying environments are already wrapped
                underlying_envs = env.envs
                if len(underlying_envs) > 0 and isinstance(underlying_envs[0], ActionMaskWrapper):
                    print("ActionMaskWrapper already present in vectorized environment.")
                else:
                    print("Wrapping vectorized environment with ActionMaskWrapper...")
                    # Wrap each underlying environment
                    wrapped_envs = [ActionMaskWrapper(underlying_env) for underlying_env in underlying_envs]
                    # Create new vectorized environment with wrapped environments
                    from stable_baselines3.common.vec_env import DummyVecEnv
                    wrapped_env = DummyVecEnv([lambda: wrapped_envs[0]])  # For single env case
                    kwargs['env'] = wrapped_env
            elif isinstance(env, ActionMaskWrapper):
                print("Environment already wrapped with ActionMaskWrapper.")
            else:
                print("Environment not wrapped with ActionMaskWrapper. Wrapping automatically...")
                # Wrap the environment with ActionMaskWrapper
                wrapped_env = ActionMaskWrapper(env)
                kwargs['env'] = wrapped_env

        # Call parent constructor with potentially modified kwargs
        super().__init__(*args, **kwargs)
        self._last_obs = None

        # After SB3 wraps the environment, we need to ensure our wrapper is still accessible
        # The actual environment used by SB3 will be vectorized, but our ActionMaskWrapper
        # should still be accessible through the original env reference
        if hasattr(self.env, 'envs') and len(self.env.envs) > 0:
            # This is a vectorized environment, get the first (and only) underlying env
            underlying_env = self.env.envs[0].env
            if isinstance(underlying_env, ActionMaskWrapper):
                print("ActionMaskWrapper found in vectorized environment")
                # Store reference to the wrapper for action masking
                self._action_mask_wrapper = underlying_env
            else:
                print("Warning: ActionMaskWrapper not found in vectorized environment")
                self._action_mask_wrapper = None
        else:
            # Not vectorized, use the env directly
            self._action_mask_wrapper = self.env if isinstance(self.env, ActionMaskWrapper) else None

    def _sample_action(self, learning_starts, action_noise=None, deterministic=False):
        """
        Override the action sampling method to apply action masking during training.
        This is called during the training loop, not predict().

        Returns:
            tuple: (unscaled_action, buffer_action) where both are numpy arrays
                   with shape (num_envs,) for multi-environment support
        """
        # For simplicity, assume single environment (num_envs=1)
        # In a real multi-env setup, you'd need to handle multiple observations

        # Get the current observation from the ActionMaskWrapper's class variable
        current_obs = ActionMaskWrapper._last_observation

        if current_obs is None:
            # Fallback: assume all actions valid
            action_mask = np.ones(self.action_space.n, dtype=bool)
            print("Training: No current observation available, using all actions as valid")
        else:
            # Extract action mask from current observation
            if isinstance(current_obs, dict) and 'action_mask' in current_obs:
                action_mask = current_obs['action_mask']
            else:
                action_mask = np.ones(self.action_space.n, dtype=bool)
                print("Training: No action mask in current observation, using all actions as valid")

        if self.replay_buffer.size() < learning_starts and not self.use_sde:
            # Before learning starts, sample random actions but respect mask
            if np.sum(action_mask) > 0:
                valid_indices = np.where(action_mask)[0]
                unscaled_action = np.array([np.random.choice(valid_indices)])  # Shape (1,)
            else:
                unscaled_action = np.array([self.action_space.sample()])  # Shape (1,)
        else:
            # During training, use the policy but apply masking
            if current_obs is not None:
                # Use the policy's observation preprocessing (same as predict method)
                obs_tensor = self.policy.obs_to_tensor(current_obs)[0]

                with th.no_grad():
                    q_values = self.policy.q_net(obs_tensor)
                    q_values = q_values.cpu().numpy().flatten()

                # Apply masking
                q_values = q_values.copy()
                q_values[~action_mask] = -np.inf

                # Exploration logic
                if deterministic or np.random.rand() > self.exploration_rate:
                    # Exploitation
                    unscaled_action = np.array([np.argmax(q_values)])  # Shape (1,)
                else:
                    # Exploration - sample from valid actions
                    valid_indices = np.where(action_mask)[0]
                    if len(valid_indices) == 0:
                        unscaled_action = np.array([self.action_space.sample()])  # Shape (1,)
                        print(f"Training: No valid actions, random action: {unscaled_action[0]}")
                    else:
                        unscaled_action = np.array([np.random.choice(valid_indices)])  # Shape (1,)
                        print(f"Training exploration: sampled action {unscaled_action[0]} from {len(valid_indices)} valid actions")
            else:
                # Fallback to random
                unscaled_action = np.array([self.action_space.sample()])  # Shape (1,)

        # Return tuple of (unscaled_action, buffer_action) - both should be the same for DQN
        return unscaled_action, unscaled_action

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        """
        Override the predict method to apply action masking during evaluation.
        """
        print(f"Predict called with deterministic={deterministic}")

        # Extract action mask before preprocessing
        if isinstance(observation, dict) and 'action_mask' in observation:
            action_mask = observation['action_mask']
            print(f"Action mask found: {action_mask.sum()}/{len(action_mask)} valid actions")
        else:
            action_mask = np.ones(self.action_space.n, dtype=bool)
            print("No action mask found, using all actions as valid")

        # Use the policy's observation preprocessing
        observation = self.policy.obs_to_tensor(observation)[0]

        # Get Q-values for all actions using the Q-network
        with th.no_grad():
            q_values = self.policy.q_net(observation)
            q_values = q_values.cpu().numpy().flatten()

        print(f"Q-values shape: {q_values.shape}, range: [{q_values.min():.3f}, {q_values.max():.3f}]")

        # Set Q-values of invalid actions to -inf
        q_values = q_values.copy()
        q_values[~action_mask] = -np.inf
        print(f"After masking - Q-values range: [{q_values[q_values != -np.inf].min():.3f}, {q_values[q_values != -np.inf].max():.3f}]")

        # Exploration logic
        if deterministic or np.random.rand() > self.exploration_rate:
            action = np.argmax(q_values)
            print(f"Exploitation: selected action {action}")
        else:
            valid_indices = np.where(action_mask)[0]
            if len(valid_indices) == 0:
                action = self.action_space.sample()
                print(f"No valid actions, random action: {action}")
            else:
                action = np.random.choice(valid_indices)
                print(f"Exploration: sampled action {action} from {len(valid_indices)} valid actions")

        return np.array(action), state


def test_environment_setup(env):
    """Test the environment setup and basic functionality."""
    print("=== Testing Environment Setup ===")

    # Handle both regular and vectorized environments
    if hasattr(env, 'reset'):  # Regular environment
        obs, info = env.reset()
        print(f"Regular environment detected")
    else:  # Vectorized environment
        obs = env.reset()
        info = {}
        print(f"Vectorized environment detected")

    print(f"Observation type: {type(obs)}")
    if isinstance(obs, dict):
        print(f"Observation keys: {obs.keys()}")
        if 'action_mask' in obs:
            print(f"Action mask shape: {obs['action_mask'].shape}")
            print(f"Valid actions: {obs['action_mask'].sum()}/{len(obs['action_mask'])}")
        else:
            print("No action_mask found in observation")
    else:
        print("Observation is not a dict")

    print(f"Action space: {env.action_space}")

    # Test a step
    action = 0  # First action
    if hasattr(env, 'step'):  # Regular environment
        next_obs, reward, done, truncated, info = env.step(action)
    else:  # Vectorized environment
        next_obs, reward, done, info = env.step([action])
        truncated = False

    print(f"Step successful: reward={reward}, done={done}")
    if isinstance(next_obs, dict):
        print(f"Next obs has action_mask: {'action_mask' in next_obs}")
    print("=== Environment Test Complete ===\n")


def test_random_actions(env, max_steps=5):
    """Test random actions to verify environment works."""
    print("=== Testing Random Actions ===")

    # Handle both regular and vectorized environments
    if hasattr(env, 'reset'):  # Regular environment
        obs, _ = env.reset()
    else:  # Vectorized environment
        obs = env.reset()

    done = False
    total_reward = 0
    step_count = 0

    while not done and step_count < max_steps:
        # Get valid actions
        if isinstance(obs, dict) and 'action_mask' in obs:
            valid_actions = np.where(obs['action_mask'])[0]
        else:
            # Fallback: assume all actions valid
            valid_actions = np.arange(env.action_space.n)

        if len(valid_actions) > 0:
            action = np.random.choice(valid_actions)
        else:
            action = env.action_space.sample()

        print(f"Step {step_count}: Action {action} (valid: {len(valid_actions)}/{env.action_space.n})")

        # Handle step for both environment types
        if hasattr(env, 'step'):  # Regular environment
            obs, reward, done, truncated, info = env.step(action)
        else:  # Vectorized environment
            obs, reward, done, info = env.step([action])
            truncated = False

        total_reward += reward
        step_count += 1
        print(f"  Reward: {reward}, Done: {done}")

    print(f"Random test complete. Total reward: {total_reward}\n")


def test_model(model, env):
    """Test the trained model."""
    print("Testing the model...")

    # Handle both regular and vectorized environments
    if hasattr(env, 'reset'):  # Regular environment
        obs, _ = env.reset()
    else:  # Vectorized environment
        obs = env.reset()

    print(f"Initial observation keys: {obs.keys() if isinstance(obs, dict) else 'Not a dict'}")
    if isinstance(obs, dict) and 'action_mask' in obs:
        print(f"Action mask shape: {obs['action_mask'].shape}")
        print(f"Valid actions: {obs['action_mask'].sum()}/{len(obs['action_mask'])}")
    else:
        print("No action mask found")

    done = False
    total_reward = 0
    step_count = 0

    while not done and step_count < 10:  # Limit steps for testing
        print(f"\n--- Step {step_count} ---")
        action, _ = model.predict(obs, deterministic=True)
        print(f"Selected action: {action}")

        # Handle step for both environment types
        if hasattr(env, 'step'):  # Regular environment
            obs, reward, done, truncated, info = env.step(action)
        else:  # Vectorized environment
            obs, reward, done, info = env.step([action])
            truncated = False

        total_reward += reward
        step_count += 1
        if isinstance(obs, dict) and 'action_mask' in obs:
            print(f"Reward: {reward}, Done: {done}, Valid actions: {obs['action_mask'].sum()}/{len(obs['action_mask'])}")
        else:
            print(f"Reward: {reward}, Done: {done}")

    print(f"\nTotal Reward after {step_count} steps: {total_reward}")


def main():
    """Main function to demonstrate the MaskableDQN implementation."""
    print("Starting MaskableDQN Standalone Implementation")
    print("=" * 50)

    try:
        # Create the base environment (no manual wrapping needed!)
        base_env = JambEnv()

        print("Base environment observation space:", base_env.observation_space)
        print("Base environment action space:", base_env.action_space)

        # Create the MaskableDQN model - it will automatically wrap the environment
        model = MaskableDQN(
            'MultiInputPolicy',  # Use MultiInputPolicy for dict observations
            env=base_env,  # Pass the base environment directly!
            learning_rate=1e-3,
            buffer_size=10000,
            learning_starts=1000,
            batch_size=32,
            tau=1.0,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=1000,
            exploration_fraction=0.1,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            max_grad_norm=10,
            verbose=1
        )

        print("Model created successfully!")

        # The environment is now automatically wrapped - let's verify
        wrapped_env = model.env  # This should be the vectorized environment
        print(f"Model's environment type: {type(wrapped_env)}")
        print(f"Is DummyVecEnv? {hasattr(wrapped_env, 'envs')}")

        # Get the underlying ActionMaskWrapper from the vectorized environment
        if hasattr(wrapped_env, 'envs') and len(wrapped_env.envs) > 0:
            underlying_env = wrapped_env.envs[0]
            print(f"Underlying environment type: {type(underlying_env)}")
            print(f"Is ActionMaskWrapper? {isinstance(underlying_env, ActionMaskWrapper)}")

        # Test environment setup - use the underlying environment for testing
        if hasattr(wrapped_env, 'envs') and len(wrapped_env.envs) > 0:
            test_env = wrapped_env.envs[0]  # Use the underlying ActionMaskWrapper
        else:
            test_env = wrapped_env

        test_environment_setup(test_env)

        # Test random actions
        test_random_actions(test_env)

        # Test model creation and basic prediction
        print("=== Testing Model Creation ===")
        # For vectorized environments, we need to reset and get observations differently
        if hasattr(wrapped_env, 'envs'):
            # Reset the underlying environment to get proper observation
            test_obs, _ = test_env.reset()
        else:
            test_obs, _ = wrapped_env.reset()

        test_action, _ = model.predict(test_obs, deterministic=True)
        print(f"Model prediction test successful: action = {test_action}")
        print("Model is ready for training!")
        print("=== Model Creation Test Complete ===\n")

        # Train the model (reduced timesteps for demonstration)
        print("Starting training...")
        model.learn(total_timesteps=1000)  # Reduced from 10000 for testing

        # Save the model
        model.save("maskable_dqn_jamb_standalone")
        print("Training complete! Model saved as 'maskable_dqn_jamb_standalone.zip'")

        # Test the trained model
        test_model(model, test_env)

        print("\n" + "=" * 50)
        print("MaskableDQN implementation completed successfully!")
        print("The model has been trained and tested.")
        print("You can load it later with: MaskableDQN.load('maskable_dqn_jamb_standalone')")

    except Exception as e:
        print(f"Error in main execution: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
