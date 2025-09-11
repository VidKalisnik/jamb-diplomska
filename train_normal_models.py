
from env2 import JambEnv
import argparse
import os

# Import our custom modules
from RewardDecomposer import RewardDecomposer
from TensorBoardLogging import TensorBoardCallback
from stable_baselines3.common.env_util import make_vec_env
from BetterObservation import BetterObservationWrapper
from sb3_contrib import MaskablePPO
from maskable_dqn import ActionMaskWrapper, MaskableDQN

def train_normal_model(timesteps=500_000, model_name="normalPPO", algorithm='ppo'):
    """
    Train a normal model that learns to play the game.
    The normal model sees the full observation and chooses actions based on it.
    """

    def create_decision_env():
        base_env = JambEnv()
        base_env = RewardDecomposer(base_env, sparseRewards=True, normalize=False)
        return BetterObservationWrapper(base_env)
        
    vec_env = make_vec_env(create_decision_env, n_envs=4)

    def linear_schedule(initial_value: float, final_value: float = 0.0):
        def func(progress_remaining: float) -> float:
            return final_value + (initial_value - final_value) * progress_remaining
        return func

    # The decision model uses the original observation space
    # and outputs actions in range [0, num_specialists-1]
    if algorithm == 'ppo':

        model = MaskablePPO(
            "MultiInputPolicy",  # Simple policy since obs space is original
            vec_env,
            n_steps=169,
            batch_size=169*4 // 4,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            vf_coef=0.3,
            max_grad_norm=0.5,
            target_kl=0.02,
            policy_kwargs=dict(net_arch=dict(pi=[256,512,256] ,vf=[128,128], ortho_init=True)),
            verbose=0,
            learning_rate=linear_schedule(3e-5, 1e-5),   # 3e-4 → 1e-5
            clip_range=linear_schedule(0.25, 0.05),      # 0.25 → 0.05
            ent_coef=0.01,         # 0.01 → 0
            tensorboard_log=f"./logs_last/{model_name}"
        )

        old_model = MaskablePPO.load("models/normalPPO_rewardShaping_ps2.zip")

        model.set_parameters(old_model.get_parameters())
        print("Loaded parameters from old model.")

    elif algorithm == 'dqn':

        env = create_decision_env()
        env = ActionMaskWrapper(env)

        model = MaskableDQN(
            "MultiInputPolicy",
            env,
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
            tensorboard_log=f"./logs_last/{model_name}"
        )

    # Create callback for logging
    callback = TensorBoardCallback(num_episodes=100)

    print("Training model...")

    model.learn(
        total_timesteps=timesteps,
        callback=callback,
        progress_bar=True
    )

    # Save the decision model
    model.save(f"models/{model_name}")

    return model

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train decision model for JambEnv")
    parser.add_argument("--timesteps", type=int, default=30_000_000, help="Total timesteps to train")
    parser.add_argument("--name", type=str, default="normalPPO", help="Name of the model")
    parser.add_argument("--algorithm", type=str, choices=['ppo', 'dqn'], default='ppo', help="RL Algorithm to use (ppo or dqn)")
    args = parser.parse_args()

    train_normal_model(timesteps=args.timesteps, model_name=args.name, algorithm=args.algorithm)
