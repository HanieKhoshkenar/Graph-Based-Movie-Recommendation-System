import random
from collections import defaultdict


class EpsilonGreedyBandit:
    """A simple epsilon-greedy bandit for adaptive recommendations.

    This class can simulate online learning from user feedback.
    """

    def __init__(self, items, epsilon=0.1, seed=42):
        random.seed(seed)

        self.items = list(items)
        self.epsilon = epsilon
        self.counts = defaultdict(int)
        self.values = defaultdict(float)

    def select_item(self):
        """Select an item using epsilon-greedy exploration."""
        if random.random() < self.epsilon:
            return random.choice(self.items)

        return max(self.items, key=lambda item: self.values[item])

    def update(self, item, reward):
        """Update the estimated value of an item after receiving feedback."""
        self.counts[item] += 1

        count = self.counts[item]
        old_value = self.values[item]

        self.values[item] = old_value + (reward - old_value) / count
