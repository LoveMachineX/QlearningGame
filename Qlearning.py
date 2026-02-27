import numpy as np


class QLearningAgent:
    """Q-learning agent"""

    def __init__(self, state_size, action_size=4, learning_rate=0.1, discount=0.95, epsilon=0.3):
        self.action_size = action_size
        self.lr = learning_rate  # learning rate α
        self.gamma = discount    # discount factor γ
        self.epsilon = epsilon   # epsilon ε

        # Q-table：key:state， value:array of Q-values for each action.
        self.q_table = {}

    def get_q_values(self, state):
        if state not in self.q_table:
            # Initialize a new state with Q-values of 0 for all actions.
            self.q_table[state] = np.zeros(self.action_size)
        return self.q_table[state]

    def choose_action(self, state):
        # ε-greedy strategy for action selection
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)  # Exploration
        else:
            q_values = self.get_q_values(state)
            return np.argmax(q_values)  # Exploitation

    def learn(self, state, action, reward, next_state, done):
        q_values = self.get_q_values(state)
        next_q_values = self.get_q_values(next_state) if not done else np.zeros(self.action_size)

        # Q-learning update formula
        target = reward + self.gamma * np.max(next_q_values)
        q_values[action] += self.lr * (target - q_values[action])
