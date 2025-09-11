from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
from collections import defaultdict

class TensorBoardCallback(BaseCallback):
    """
    Custom callback for logging to TensorBoard.
    This uses the STANDARD Stable Baselines callback methods that are actually called by learn().
    """

    def __init__(self, verbose=0, num_episodes=100):
        super().__init__(verbose)
        self.episode_count = 0
        self.recent_episodes_scores = []
        self.num_episodes = num_episodes
        self.episode_reward = 0

    def _on_step(self):
        """
        Called at EVERY step during training.
        This is where you detect episode ends and log data.
        Returns True to continue training, False to stop.
        """
        # Get current step data
        rewards = self.locals.get('rewards', [])
        dones = self.locals.get('dones', [])
        infos = self.locals.get('infos', [])

        # Handle multiple environments (vectorized)
        for i, (reward, done, info) in enumerate(zip(rewards, dones, infos)):

            self.episode_reward += reward

            if done:
                # Episode ended - log the data
                self._log_episode_data(info)

        return True  # Continue training

    def _log_episode_data(self,info):
        """
        Custom method to log individual episode data.
        Called from _on_step() when an episode ends.
        """
        self.episode_count += 1

        # Basic episode logging
        self.logger.record("episode/reward", self.episode_reward)
        self.logger.record("episode/count", self.episode_count)

        self.episode_reward = 0

        # === LOG ENVIRONMENT DATA FROM INFO ===
        if info and isinstance(info, dict):
            # Log score components
            if 'score_components' in info:
                self.recent_episodes_scores.append(info['score_components'])

            # Limit the number of stored episodes
            if len(self.recent_episodes_scores) >= self.num_episodes:
                self.log_stats(self.recent_episodes_scores)
                self.recent_episodes_scores = []
                
                
    def log_stats(self, data):
        """
        Log statistics with three clear levels:
        1. Individual: scorecard_component/mean (e.g., up_upper/mean)
        2. Scorecard: scorecard/mean (e.g., up/mean - average across all components)
        3. Global: all/mean (average across all scorecards and components)
        """
        individual_scores = defaultdict(list)  # up_upper -> [scores...]
        scorecard_scores = defaultdict(list)   # up -> [all component scores...]
        all_scores = []                        # [all scores from everywhere...]

        # Collect data at three levels
        for episode_data in data:  # data is list of episodes
            all_scores.append(0)  # Placeholder to ensure all_scores is defined

            for scorecard, components in episode_data.items():  # scorecard: 'up', 'down', etc.
                scorecard_episode_scores = []

                for component, score in components.items():  # component: 'upper', 'lower', etc.
                    # Level 1: Individual component scores
                    key = f"{scorecard}_{component}"  # e.g., "up_upper"
                    individual_scores[key].append(score)

                    # Collect for scorecard level
                    scorecard_episode_scores.append(score)

                # Level 2: Scorecard-level (average across components for this episode)
                if scorecard_episode_scores:
                    scorecard_sum = np.sum(scorecard_episode_scores)
                    scorecard_scores[scorecard].append(scorecard_sum)

                    # Level 3: Global (all individual scores)
                    all_scores[-1] += scorecard_sum


        # Log Level 1: Individual component means (averaged over episodes)
        for component_key, scores in individual_scores.items():
            if scores:  # Only log if we have data
                mean_score = float(np.mean(scores))
                scorecard, component = component_key.split('_', 1)
                self.logger.record(f"{scorecard}/{component}/mean", mean_score)

        # Log Level 2: Scorecard means (averaged over components and episodes)
        for scorecard, scores in scorecard_scores.items():
            if scores:  # Only log if we have data
                mean_score = float(np.mean(scores))
                self.logger.record(f"{scorecard}/mean", mean_score)

        # Log Level 3: Global statistics (across all scorecards, components, episodes)
        if all_scores:
            global_mean = float(np.mean(all_scores))
            global_std = float(np.std(all_scores, ddof=1)) if len(all_scores) > 1 else 0.0
            global_min = float(np.min(all_scores))
            global_max = float(np.max(all_scores))

            self.logger.record("all/mean", global_mean)
            self.logger.record("all/std", global_std)
            self.logger.record("all/min", global_min)
            self.logger.record("all/max", global_max)

# === HOW TO USE ===
# Simply pass the callback to learn() - SB3 will call the methods automatically
# callback = TensorBoardCallback(verbose=1)
# model.learn(total_timesteps=10000, callback=callback)