import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from sb3_contrib.common.maskable.distributions import MaskableCategoricalDistribution
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
import torch
from stable_baselines3 import PPO
from env2 import JambEnv
import argparse
import os

from CustomObservationWrapper import CustomObservationWrapper
from RewardDecomposer import RewardDecomposer
from TensorBoardLogging import TensorBoardCallback
from maskable_dqn import MaskableDQN, ActionMaskWrapper
from stable_baselines3.common.env_util import make_vec_env
from BetterObservation import BetterObservationWrapper

def train_specialist_agents(train_timesteps = 1_000_000, save_path="specialists", algorithm="ppo"):

    scorecards = ['down', 'up', 'free', 'choose']
    components = ['maxmin','lower', 'upper']

    def wrapped_env_func(fullreward = False, scorecard='up', component='lower'):
        base_env = JambEnv()
        reward_decomposer = RewardDecomposer(base_env, fullreward=fullreward, scorecard=scorecard, component=component)
        #specialist_env = CustomObservationWrapper(reward_decomposer, scorecard=scorecard, component=component)
        specialist_env = BetterObservationWrapper(reward_decomposer)
        return specialist_env



    for scorecard in scorecards:
        for component in components:
            print(f"Training specialist agent for {scorecard}_{component}")
            callback = TensorBoardCallback()

            if algorithm == "ppo":
                env = wrapped_env_func(fullreward = True, scorecard=scorecard, component=component)   
                vec_env = make_vec_env(wrapped_env_func, n_envs=4)
                model = MaskablePPO(
                    "MultiInputPolicy",
                        vec_env,
                        n_steps=169,
                        batch_size=169 * 16 // 4,
                        n_epochs=10,
                        learning_rate=3e-4,
                        gamma=0.99,
                        gae_lambda=0.95,
                        ent_coef=0.05,
                        vf_coef=0.5,
                        max_grad_norm=0.5,
                        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[128, 128])),
                        verbose=0,
                        tensorboard_log="./logs/" + save_path + "/" + scorecard + "_" + component + "/"
                ) 

                model.learn(total_timesteps=train_timesteps, callback=callback, progress_bar=True)
            elif algorithm == "dqn":
                env = wrapped_env_func(fullreward = False, scorecard=scorecard, component=component)
                env = ActionMaskWrapper(env)  # Wrap with ActionMaskWrapper
                model = MaskableDQN(
                    'MultiInputPolicy',  # Use MultiInputPolicy for dict observations
                    env=env,  # Pass the base environment directly!
                    learning_rate=1e-3,
                    buffer_size=10000,
                    learning_starts=1000,
                    batch_size=32,
                    tau=1.0,
                    gamma=0.99,
                    train_freq=4,
                    gradient_steps=1,
                    target_update_interval=1000,
                    exploration_fraction=1,
                    exploration_initial_eps=1.0,
                    exploration_final_eps=0.05,
                    max_grad_norm=10,
                    verbose=0,
                    tensorboard_log="./logs/" + save_path + "/" + scorecard + "_" + component + "/"
                )
                
                model.learn(total_timesteps=train_timesteps, callback=callback, progress_bar=True)

            model.save('models/' + save_path + "/" + scorecard + "_" + component + "_" + algorithm)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train specialist agents for Jamb game.")
    parser.add_argument("--train-timesteps", type=int, default=1_000_000, help="Number of training timesteps.")
    parser.add_argument("--save-path", type=str, default="specialists/", help="Path to save the models.")
    parser.add_argument("--algorithm", type=str, default="ppo", choices=["ppo", "dqn"], help="RL algorithm to use.")

    args = parser.parse_args()

    train_specialist_agents(train_timesteps=args.train_timesteps, save_path=args.save_path, algorithm=args.algorithm)