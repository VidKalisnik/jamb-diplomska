
from env3 import JambEnv
import argparse
import os

# Import our custom modules
from RewardDecomposer import RewardDecomposer
from TensorBoardLogging import TensorBoardCallback
from stable_baselines3.common.env_util import make_vec_env
from BetterObservation import BetterObservationWrapper
from sb3_contrib import MaskablePPO
from maskable_dqn import ActionMaskWrapper

def train_normal_model(timesteps=500_000, model_name="PPO"):
    """
    Train a normal model that learns to play the game.
    The normal model sees the full observation and chooses actions based on it.
    """

    def create_env():
        base_env = JambEnv()
        return RewardDecomposer(base_env, sparseRewards=True, normalize=False)

    vec_env = make_vec_env(create_env, n_envs=16)

    def linear_schedule(initial_value: float, final_value: float = 0.0):
        def func(progress_remaining: float) -> float:
            return final_value + (initial_value - final_value) * progress_remaining
        return func


    model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            n_steps=130,    # 130, ker je vsako epizodo 130 korakov, se pravi en update na n_envs size epizod
            batch_size=130*4 // 4,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            vf_coef=0.3,
            max_grad_norm=0.5,
            target_kl=0.02,
            policy_kwargs=dict(net_arch=dict(pi=[256,512,256] ,vf=[128,128], ortho_init=True)),
            verbose=0,
            learning_rate=linear_schedule(3e-4, 1e-5),   # 3e-4 → 1e-5
            clip_range=linear_schedule(0.25, 0.05),      # 0.25 → 0.05
            ent_coef=0.01,         # 0.01 → 0
            tensorboard_log=f"./logs_new/{model_name}"
        )

        # ce bomo vzeli star model
        #old_model = MaskablePPO.load("models/normalPPO_rewardShaping_ps2.zip")
        #model.set_parameters(old_model.get_parameters())
        #print("Loaded parameters from old model.")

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
    parser.add_argument("--timesteps", type=int, default=10_000_000, help="Total timesteps to train")
    parser.add_argument("--name", type=str, default="PPO", help="Name of the model")
    args = parser.parse_args()

    train_normal_model(timesteps=args.timesteps, model_name=args.name)
