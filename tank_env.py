import numpy as np

class TankEnv:
    """
    Custom RL Environment for LH2 Cryogenic Tank
    Based on your DA1 model: dh/dt = (1/A)*Qin - (1/AR)*h
    """

    def __init__(self):
        # Tank parameters (same as your DA)
        self.A = 1.0
        self.R = 1.0
        self.dt = 0.05       # Time step
        self.t_max = 10.0    # Episode length
        self.h_ref = 1.0     # Target level

        # Physical limits
        self.h_min = 0.0
        self.h_max = 2.0
        self.Qin_min = 0.0
        self.Qin_max = 3.0

        # Discrete actions (Q-learning needs discrete actions)
        # Agent picks one of these flow rates
        self.actions = np.linspace(0.0, 3.0, 10)
        # = [0.0, 0.33, 0.66, 1.0, 1.33, 1.66, 2.0, 2.33, 2.66, 3.0]

        self.n_actions = len(self.actions)

    def reset(self):
        """Reset tank to empty — start of new episode"""
        self.h = 0.0
        self.t = 0.0
        return self._get_state()

    def _get_state(self):
        """
        State = [liquid level, error]
        Both rounded to 1 decimal for Q-table discretization
        """
        error = self.h_ref - self.h
        # Discretize: round to nearest 0.1
        h_disc = round(self.h, 1)
        e_disc = round(error, 1)
        return (h_disc, e_disc)

    def step(self, action_index):
        """
        Agent picks an action index (0-9)
        We convert it to actual Qin value
        """
        Qin = self.actions[action_index]

        # Your DA1 tank equation
        dhdt = (1/self.A)*Qin - (1/(self.A*self.R))*self.h
        self.h = self.h + dhdt * self.dt
        self.t = self.t + self.dt

        # Clamp level to physical bounds
        self.h = np.clip(self.h, self.h_min, self.h_max)

        # Calculate reward
        error = abs(self.h_ref - self.h)

        if error < 0.01:
            reward = 10.0        # Bonus: very close to target!
        elif error < 0.05:
            reward = 2.0         # Good: close enough
        else:
            reward = -error      # Bad: penalize distance from target

        # Check if episode is done
        done = self.t >= self.t_max

        new_state = self._get_state()

        return new_state, reward, done
    # ── Quick Test ───────────────────────────────────────────────
if __name__ == "__main__":
    env = TankEnv()
    state = env.reset()
    print(f"Initial state: {state}")

    for i in range(5):
        action = 5               # Pick action index 5 = Qin of 1.66
        state, reward, done = env.step(action)
        print(f"Step {i+1}: state={state}, reward={reward:.3f}")