# simple_maskable_pipeline.py
"""
Simple Maskable Agent Training Pipeline for Jamb Game

This script provides a simplified training pipeline for MaskablePPO or MaskableDQN agents
that can handle action masking for the Jamb dice game. It includes customizable reward
shaping and default TensorBoard logging.

Features:
- Support for MaskablePPO and MaskableDQN algorithms
- Customizable reward shaping wrapper
- Action masking support
- TensorBoard integration with default logging
- Command-line interface

USAGE EXAMPLES:
    # Train MaskablePPO (default)
    python simple_maskable_pipeline.py --timesteps 100000 --model-name ppo_agent
    
    # Train MaskableDQN
    python simple_maskable_pipeline.py --algorithm dqn --timesteps 100000 --model-name dqn_agent
    
    # Custom reward shaping
    python simple_maskable_pipeline.py --intermediate-reward 0.1 --score-scale 0.01

The script uses default TensorBoard logging provided by Stable Baselines 3, including:
- Episode rewards and lengths
- Training loss and metrics
- Exploration statistics

Author: Generated from meta_maskable_pipeline.py
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
import torch
from env2 import JambEnv
import argparse
import os

# Import the working MaskableDQN implementation
from maskable_dqn import MaskableDQN, ActionMaskWrapper

# ============================================================
# 1) Reward wrapper for customizable reward shaping
# ============================================================
class RewardWrapper(gym.Wrapper):
    """Wrapper that allows customizable reward shaping for Jamb game.
    
    This wrapper provides flexibility to modify reward signals while maintaining
    access to the full game score and component scores for logging purposes.
    
    You can edit the _shape_reward method to implement different reward strategies.
    """
    
    def __init__(self, env, reward_config=None):
        super().__init__(env)
        
        # Default reward configuration
        self.reward_config = reward_config or {
            'use_final_score': True,      # Use final game score as reward
            'intermediate_reward': 0.0,   # Reward during episode steps
            'normalize_score': False,     # Whether to normalize scores
            'score_scale': 1.0,          # Scale factor for scores
        }
        
        # For logging purposes, we'll track component scores
        self.episode_scores = []
        
    def _shape_reward(self, reward, done, info):
        """Customize this method to implement different reward shaping strategies.
        
        Args:
            reward: Original reward from environment
            done: Whether episode is finished
            info: Additional info from environment step
            
        Returns:
            Modified reward value
        """
        
        if done:
            # At episode end, we can access the full game score
            try:
                final_score = None
                # Try to access game score from the unwrapped environment
                game_obj = getattr(self.env, 'game', None)
                if game_obj is not None:
                    total_score_method = getattr(game_obj, 'total_score', None)
                    if total_score_method is not None:
                        final_score = float(total_score_method())
                
                # Store component scores for logging
                score_components = info.get('score_components', {})
                self.episode_scores.append({
                    'total': final_score,
                    'components': score_components
                })
                
                # Apply reward shaping
                if self.reward_config['use_final_score'] and final_score is not None:
                    shaped_reward = final_score * self.reward_config['score_scale']
                else:
                    shaped_reward = reward
                    
                if self.reward_config['normalize_score'] and final_score is not None:
                    # You can implement normalization here if needed
                    shaped_reward = shaped_reward / 100.0  # Example normalization
                
                return shaped_reward
                
            except Exception as e:
                # Fallback to original reward if score extraction fails
                return reward
        else:
            # During episode, return intermediate reward
            return self.reward_config['intermediate_reward']
    
    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        
        # Add action mask to info if available
        action_masks_method = getattr(self.env, 'action_masks', None)
        if action_masks_method is not None:
            try:
                info['action_mask'] = action_masks_method()
            except Exception as e:
                pass  # Silently handle errors in production
        
        # Apply reward shaping
        shaped_reward = self._shape_reward(reward, done, info)
        
        return obs, shaped_reward, done, truncated, info
    
    def reset(self, **kwargs):
        # Clear episode scores when starting new episode
        self.episode_scores = []
        obs, info = self.env.reset(**kwargs)
        
        # Add action mask to info if available
        action_masks_method = getattr(self.env, 'action_masks', None)
        if action_masks_method is not None:
            try:
                info['action_mask'] = action_masks_method()
            except Exception as e:
                print(f"DEBUG: Error getting action mask in reset: {e}")
        
        return obs, info
    
    def action_masks(self):
        """Expose action_masks method from the underlying environment."""
        action_masks_method = getattr(self.env, 'action_masks', None)
        if action_masks_method is not None:
            try:
                return action_masks_method()
            except Exception as e:
                print(f"DEBUG: Error getting action masks: {e}")
        
        # Fallback: return all actions as valid
        action_space = getattr(self.env, 'action_space', None)
        if action_space is not None and hasattr(action_space, 'n'):
            return np.ones(action_space.n, dtype=bool)
        else:
            # Ultimate fallback
            return np.ones(52, dtype=bool)  # Default action space size
    
    def get_episode_scores(self):
        """Get scores from the most recent episode for logging."""
        return self.episode_scores[-1] if self.episode_scores else None

# ============================================================
# 2) Training function
# ============================================================
def train_maskable_agent(env_fn, total_timesteps=500_000, reward_config=None, model_name="maskable_agent", algorithm="ppo", log_dir="./logs"):
    """Train a MaskablePPO or MaskableDQN agent with customizable reward shaping.
    
    Args:
        env_fn: Function that returns the environment
        total_timesteps: Total training timesteps
        reward_config: Dictionary with reward shaping configuration
        model_name: Name for saving the model
        algorithm: "ppo" or "dqn"
        log_dir: Directory for TensorBoard logs
    """
    
    # Create vectorized environment
    n_envs = 16  # Restore to 16 environments
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize
    
    def wrapped_env_fn():
        env = env_fn()
        return RewardWrapper(env, reward_config)
    
    vec_env = make_vec_env(wrapped_env_fn, n_envs=n_envs)
    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True)
    
    # Verify action masking is properly configured
    try:
        from sb3_contrib.common.maskable.utils import get_action_masks
        masks = get_action_masks(vec_env)
        if masks is not None:
            valid_actions = [sum(env_mask) for env_mask in masks]
            print(f"✓ Action masking configured: {valid_actions[0]}/{len(masks[0])} actions available per environment")
        else:
            print("⚠ Warning: Action masking may not work - get_action_masks returned None")
    except Exception as e:
        print(f"⚠ Warning: Could not verify action masking setup: {e}")
        print("   This doesn't necessarily mean masking isn't working - SB3 may handle it internally")
    
    # Create the model based on algorithm choice
    if algorithm.lower() == "ppo":
        # Make n_steps proportional to total_timesteps to avoid early stopping
        # n_steps should be small enough that we can do multiple updates within total_timesteps
        n_steps = min(2048, max(32, total_timesteps // (n_envs * 4)))  # At least 4 updates
        
        model = MaskablePPO(
            "MultiInputPolicy",
            vec_env,
            n_steps=n_steps,
            batch_size=min(256, n_steps * n_envs),  # Make sure batch_size isn't larger than collected steps
            n_epochs=10,
            learning_rate=3e-4,
            gamma=0.999,
            gae_lambda=0.99,
            ent_coef=0.05,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=dict(pi=[256, 512, 256], vf=[128, 128])),
            verbose=0,
            tensorboard_log=log_dir,  # Restore TensorBoard logging
        )
        print(f"PPO n_steps set to: {n_steps} (will collect {n_steps * n_envs} steps per update)")
    elif algorithm.lower() == "dqn":
        # Use the working MaskableDQN implementation with proper action masking
        print("Using custom MaskableDQN with action masking support")
        
        # Create base environment - let MaskableDQN handle the wrapping internally
        base_env = env_fn()
        
        # Create vectorized environment with RewardWrapper
        vec_env = make_vec_env(lambda: RewardWrapper(base_env, reward_config), n_envs=1)  # Single env for DQN
        vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True)
        
        model = MaskableDQN(
            "MultiInputPolicy",
            env=vec_env,  # Pass the vectorized environment - MaskableDQN will handle wrapping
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
            verbose=0,
            tensorboard_log=log_dir,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. Choose 'ppo' or 'dqn'.")
    
    # Verify this is a maskable model
    if "Maskable" in str(type(model)):
        print(f"✓ Using Maskable{algorithm.upper()} with action masking support")
    else:
        print(f"⚠ Warning: Not using a maskable model - action masking may not work")
    
    # Train the model
    print(f"Training Maskable{algorithm.upper()} for {total_timesteps} timesteps...")
    print(f"Reward config: {reward_config}")
    print(f"Logs will be saved to: {log_dir}")
    print(f"Model will be saved as: {model_name}")
    
    try:
        model.learn(total_timesteps=total_timesteps, progress_bar=True)
        print("Training completed successfully!")
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        print("Training failed, but attempting to save model anyway...")
        return None
    
    # Save the model
    os.makedirs("models", exist_ok=True)
    save_path = f"models/{model_name}"
    try:
        model.save(save_path)
        print(f"Model saved to: {save_path}.zip")
    except Exception as e:
        print(f"Error saving model: {e}")
    
    return model

# ============================================================
# 4) Environment function
# ============================================================
def base_env_fn():
    """Base environment function - returns JambEnv."""
    return JambEnv()

# ============================================================
# 5) Main training function
# ============================================================
def main_training(total_timesteps=500_000, reward_config=None, model_name="maskable_agent", algorithm="ppo"):
    """Main training function with customizable reward shaping and algorithm selection.
    
    Args:
        total_timesteps: Number of training timesteps
        reward_config: Dictionary with reward configuration
        model_name: Name for the saved model
        algorithm: "ppo" or "dqn"
    """
    
    # Default reward configuration
    if reward_config is None:
        reward_config = {
            'use_final_score': True,
            'intermediate_reward': 0.0,
            'normalize_score': False,
            'score_scale': 1.0,
        }
    
    # Set up logging directory
    log_dir = f"./logs/{model_name}"
    os.makedirs(log_dir, exist_ok=True)
    
    print("=== SIMPLE MASKABLE AGENT TRAINING ===")
    print(f"Algorithm: Maskable{algorithm.upper()}")
    print(f"Model name: {model_name}")
    print(f"Total timesteps: {total_timesteps}")
    print(f"Reward configuration: {reward_config}")
    print(f"TensorBoard logs: {log_dir}")
    print()
    
    # Print environment info
    print("=== ENVIRONMENT INFO ===")
    test_env = base_env_fn()
    obs, info = test_env.reset()
    print(f"Observation space: {test_env.observation_space}")
    print(f"Action space: {test_env.action_space}")
    print()
    
    # Train the model
    model = train_maskable_agent(
        base_env_fn,
        total_timesteps=total_timesteps,
        reward_config=reward_config,
        model_name=model_name,
        algorithm=algorithm,
        log_dir=log_dir
    )
    
    if model is not None:
        print("Training completed!")
    else:
        print("Training failed!")
    
    return model

# ============================================================
# 6) Command line interface
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a simple MaskablePPO or MaskableDQN agent for Jamb with customizable reward shaping")
    
    parser.add_argument(
        "--timesteps",
        type=int,
        default=5_000_000,
        help="Total training timesteps (default: 5_000_000)"
    )
    
    parser.add_argument(
        "--model-name",
        type=str,
        default="maskable_agent",
        help="Name for the saved model (default: maskable_agent)"
    )
    
    parser.add_argument(
        "--algorithm",
        type=str,
        choices=["ppo", "dqn"],
        default="ppo",
        help="Algorithm to use: 'ppo' for MaskablePPO or 'dqn' for MaskableDQN (default: ppo)"
    )
    
    parser.add_argument(
        "--use-final-score",
        action="store_true",
        default=True,
        help="Use final game score as reward (default: True)"
    )
    
    parser.add_argument(
        "--intermediate-reward",
        type=float,
        default=0.0,
        help="Reward given during episode steps (default: 0.0)"
    )
    
    parser.add_argument(
        "--normalize-score",
        action="store_true",
        default=False,
        help="Normalize the final score (default: False)"
    )
    
    parser.add_argument(
        "--score-scale",
        type=float,
        default=1.0,
        help="Scale factor for scores (default: 1.0)"
    )
    
    args = parser.parse_args()
    
    # Build reward configuration from arguments
    reward_config = {
        'use_final_score': args.use_final_score,
        'intermediate_reward': args.intermediate_reward,
        'normalize_score': args.normalize_score,
        'score_scale': args.score_scale,
    }
    
    print("Configuration:")
    print(f"  Timesteps: {args.timesteps}")
    print(f"  Model name: {args.model_name}")
    print(f"  Algorithm: {args.algorithm.upper()}")
    print(f"  Use final score: {args.use_final_score}")
    print(f"  Intermediate reward: {args.intermediate_reward}")
    print(f"  Normalize score: {args.normalize_score}")
    print(f"  Score scale: {args.score_scale}")
    print()
    
    # Run training
    main_training(
        total_timesteps=args.timesteps,
        reward_config=reward_config,
        model_name=args.model_name,
        algorithm=args.algorithm
    )
