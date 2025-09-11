from stable_baselines3 import PPO
from env2 import JambEnv
import argparse
import os

# Import our custom modules
from CustomObservationWrapper import CustomObservationWrapper
from RewardDecomposer import RewardDecomposer
from TensorBoardLogging import TensorBoardCallback
from DecisionWrapperEnv import DecisionWrapperEnv, load_specialists
from stable_baselines3.common.env_util import make_vec_env


def train_decision_model(specialists_path="specialists", timesteps=500_000):
    """
    Train a decision model that learns to select which specialist to use.
    The decision model sees the full observation and chooses which specialist to delegate to.
    """

    def create_decision_env():
        base_env = JambEnv()
        base_env = RewardDecomposer(base_env, fullreward=True)
        base_env = CustomObservationWrapper(base_env)
        return DecisionWrapperEnv(base_env, "specialists_ppo")

    vec_env = make_vec_env(create_decision_env, n_envs=64)

    def linear_schedule(initial_value: float, final_value: float = 0.0):
        def func(progress_remaining: float) -> float:
            return final_value + (initial_value - final_value) * progress_remaining
        return func

    # The decision model uses the original observation space
    # and outputs actions in range [0, num_specialists-1]
    decision_model = PPO(
        "MultiInputPolicy",  # Simple policy since obs space is original
        vec_env,
        n_steps=169 * 2,
        batch_size=169*64 // 4,
        n_epochs=10,
        gamma=0.999,
        gae_lambda=0.95,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.02,
        policy_kwargs=dict(net_arch=dict(pi=[256,256,256], ortho_init=True)),
        verbose=0,
        learning_rate=linear_schedule(1e-4, 1e-5),   # 1e-4 → 1e-5
        clip_range=linear_schedule(0.25, 0.05),      # 0.25 → 0.05
        ent_coef=0.01,         # 0.01 → 0
        tensorboard_log="./logs/"+specialists_path+"/decision_model/"
    )

    # Create callback for logging
    callback = TensorBoardCallback(num_episodes=100)

    print("Training decision model...")

    decision_model.learn(
        total_timesteps=timesteps,
        callback=callback,
        progress_bar=True
    )

    # Save the decision model
    decision_model.save("models/"+specialists_path+"/decision_model")
    print(f"Decision model saved to models/{specialists_path}/decision_model")

    return decision_model

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train decision model for JambEnv")
    parser.add_argument("--specialists_path", type=str, default="specialists", help="Path to specialists directory")
    parser.add_argument("--timesteps", type=int, default=30_000_000, help="Total timesteps to train")
    args = parser.parse_args()

    train_decision_model(specialists_path=args.specialists_path, timesteps=args.timesteps)

    train_decision_model()