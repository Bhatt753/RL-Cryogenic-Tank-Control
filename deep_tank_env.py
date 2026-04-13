import numpy as np
import gymnasium as gym
from gymnasium import spaces

class DeepTankEnv(gym.Env):
    """
    Deep RL Environment for LH2 Cryogenic Tank
    Trained WITH noise and disturbance
    so agent learns to handle real world conditions
    """

    def __init__(self):
        super(DeepTankEnv, self).__init__()

        # Tank parameters
        self.A = 1.0
        self.R = 1.0
        self.dt = 0.05
        self.t_max = 10.0

        # Target level
        self.h_ref = 1.0

        # Physical limits
        self.h_min = 0.0
        self.h_max = 2.0

        # Noise settings
        self.noise_std = 0.02

        # Disturbance settings
        self.disturbance_on = True
        self.disturbance_size = 0.0

        # Discrete actions
        self.action_space = spaces.Discrete(10)
        self.actions = np.linspace(0.0, 3.0, 10)

        # Observation space: [h, error, h_ref]
        self.observation_space = spaces.Box(
            low  = np.array([0.0, -2.0, 0.0]),
            high = np.array([2.0,  2.0, 2.0]),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Random target each episode
        self.h_ref = np.random.choice(
            [0.3, 0.5, 0.7, 0.8,
             1.0, 1.2, 1.5, 1.7]
        )

        self.h = 0.0
        self.t = 0.0

        # Random disturbance time each episode
        self.dist_time = np.random.uniform(3.0, 7.0)

        # Random disturbance size each episode
        self.disturbance_size = np.random.uniform(0.1, 0.3)

        # Flag to apply disturbance only once
        self.dist_applied = False

        return self._get_obs(), {}

    def _get_obs(self):
        # Add sensor noise to measurement
        noise = np.random.normal(0, self.noise_std)
        h_noisy = np.clip(self.h + noise, 0.0, 2.0)
        error = self.h_ref - h_noisy
        return np.array(
            [h_noisy, error, self.h_ref],
            dtype=np.float32
        )

    def step(self, action):
        Qin = self.actions[action]

        # Apply disturbance once at random time
        if (self.disturbance_on and
                not self.dist_applied and
                self.t >= self.dist_time):
            self.h = max(
                self.h - self.disturbance_size, 0.0
            )
            self.dist_applied = True

        # Tank physics
        dhdt = (1/self.A)*Qin - (1/(self.A*self.R))*self.h
        self.h = self.h + dhdt * self.dt
        self.h = np.clip(self.h, self.h_min, self.h_max)
        self.t += self.dt

        # Reward based on real level (not noisy)
        error = abs(self.h_ref - self.h)

        if error < 0.01:
            reward = 10.0
        elif error < 0.05:
            reward = 2.0
        elif error < 0.1:
            reward = 0.5
        else:
            reward = -error

        done = self.t >= self.t_max
        truncated = False

        return self._get_obs(), reward, done, truncated, {}