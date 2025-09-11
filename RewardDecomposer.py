import gymnasium as gym


MAX_SCORE = 1500
MIN_SCORE = 300

class RewardDecomposer(gym.Wrapper):

    def __init__(self, env, fullreward= False, component="upper", scorecard="up", sparseRewards = False, normalize = False):
        super().__init__(env)
        self.component = component
        self.scorecard = scorecard
        self.fullreward = fullreward
        self.sparseRewards = sparseRewards
        self.normalize = normalize

        if self.fullreward:
            self.component = None
            self.scorecard = None

        # buffer of final episode rewards for batch-mean computation
        self._batch_rewards: list[float] = []

        self.upper_categories = [
            "ones", "twos", "threes", "fours", "fives", "sixes"
        ]

        self.maxmin_categories = [
            "ones", "max", "min"
        ]

        self.lower_categories = [
            "triple", "fullfull_house", "ladder", "poker", "jamb"
        ]

        self.recent_scores = []

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)

        #if self.sparseRewards:
        #    return obs, reward, done, truncated, info

        # If episode finished, handle reward based on mode
        if done:
            if self.fullreward:

                reward = float(self.env.game.total_score())
       
            elif self.sparseRewards:

                reward = 0

            elif self.component is not None:
                # For specialists: use component score
                try:
                    final = info.get("score_components", {}).get(self.scorecard, {}).get(self.component, reward)
                    final = float(final) if final is not None else None
                except Exception:
                    final = None
                final = final if final is not None else reward

                reward = final

        else:

            if self.sparseRewards:
                reward = reward

            elif self.fullreward or self.component == "maxmin":
                # For meta learner: during episode, zero out reward (only final counts)
                reward = 0
            else:

                # During the episode, only give non-zero reward for actions that belong to the component.
                # This helps shape behaviour but these intermediate rewards are NOT logged for batch means.
                transform_action = getattr(self.env.unwrapped, '_transform_action', lambda x: x)
                act = transform_action(action)
                if self.component == "upper":
                    if act[0] == self.scorecard and act[1] in self.upper_categories:
                        reward = reward
                    else:
                        reward = 0

                elif self.component == "maxmin":
                    if act[0] == self.scorecard:
                        reward = reward
                    else:
                        reward = 0

                elif self.component == "lower":
                    if act[0] == self.scorecard and act[1] in self.lower_categories:
                        reward = reward
                    else:
                        reward = 0


        if self.normalize:
            reward = 2 * (reward - MIN_SCORE) / (MAX_SCORE - MIN_SCORE) - 1

        return obs, reward, done, truncated, info

    def _get_obs(self):
        """Get the current observation."""
        return self.env._get_obs()
    
    
