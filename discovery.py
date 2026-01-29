"""
TTT with constant β (entropic advantages) + ε-greedy reuse
"""
import numpy as np
import torch
from dataclasses import dataclass


@dataclass
class State:
    id: str
    value: float
    code: str = ""


# =============================================================================
# 1. Entropic Advantages with Constant β
# =============================================================================

def compute_entropic_advantages(rewards: torch.Tensor, beta: float) -> torch.Tensor:
    """
    Compute advantages using entropic (leave-one-out softmax) weighting.
    
    w_i = exp(β * r_i) / Z_i  where Z_i = (1/(k-1)) * Σ_{j≠i} exp(β * r_j)
    advantage_i = w_i - 1
    
    Args:
        rewards: Shape (k,) rewards for k rollouts in a group
        beta: Temperature parameter (higher = more peaked toward best)
    
    Returns:
        advantages: Shape (k,) advantages, sum to 0
    """
    # Numerical stability: subtract max
    r_safe = rewards - rewards.max()
    e = torch.exp(beta * r_safe)
    k = len(rewards)
    
    if k == 1:
        return torch.zeros(1)
    
    # Leave-one-out normalization: Z_i excludes sample i
    Z = (e.sum() - e) / (k - 1)
    w = e / (Z + 1e-12)
    return w - 1.0


# =============================================================================
# 2. ε-Greedy Reuse Sampler
# =============================================================================

class EpsilonGreedySampler:
    """
    Maintains a buffer of top-k states.
    Sampling: with prob ε pick random from buffer, else pick best.
    """
    
    def __init__(self, buffer_size: int = 8, epsilon: float = 0.125):
        self.buffer_size = buffer_size
        self.epsilon = epsilon
        self._states: list[State] = []
    
    def sample(self) -> State:
        """Sample a state using ε-greedy strategy."""
        if not self._states:
            raise ValueError("Buffer empty!")
        
        if np.random.random() < self.epsilon and len(self._states) > 1:
            # Exploration: random state
            return np.random.choice(self._states)
        else:
            # Exploitation: best state (buffer is sorted)
            return self._states[0]
    
    def update(self, new_states: list[State]):
        """Add new states and keep top-k by value."""
        self._states.extend(new_states)
        self._states.sort(key=lambda s: s.value, reverse=True)
        self._states = self._states[:self.buffer_size]


# =============================================================================
# 3. TTT Loop (Simplified)
# =============================================================================

def ttt_loop(
    num_iterations: int = 10,
    group_size: int = 4,
    beta: float = 2.0,
    epsilon: float = 0.125,
):
    """
    Simplified TTT loop with constant β + ε-greedy reuse.
    """
    sampler = EpsilonGreedySampler(buffer_size=8, epsilon=epsilon)
    
    # Initialize with a seed state
    sampler.update([State(id="init", value=0.0, code="# initial code")])
    
    for step in range(num_iterations):
        # 1. Sample parent state (ε-greedy)
        parent = sampler.sample()
        print(f"\nStep {step}: Sampled parent '{parent.id}' (value={parent.value:.2f})")
        
        # 2. Generate rollouts (simulate LLM generating variants)
        child_values = np.random.randn(group_size) + parent.value + 0.5  # Simulate improvement
        rewards = torch.tensor(child_values, dtype=torch.float32)
        
        # 3. Compute entropic advantages with constant β
        advantages = compute_entropic_advantages(rewards, beta=beta)
        
        print(f"   Rewards:    {rewards.numpy().round(2)}")
        print(f"   Advantages: {advantages.numpy().round(2)}")
        
        # 4. Train on (observation, action, advantage) tuples
        # ... policy gradient update would go here ...
        
        # 5. Add improved children to buffer
        best_idx = int(rewards.argmax())
        if rewards[best_idx] > parent.value:
            new_state = State(
                id=f"s{step}",
                value=float(rewards[best_idx]),
                code=f"# improved code from step {step}"
            )
            sampler.update([new_state])
            print(f"   Added '{new_state.id}' to buffer (value={new_state.value:.2f})")
        
        # Show buffer state
        print(f"   Buffer: {[(s.id, round(s.value, 2)) for s in sampler._states[:4]]}")


if __name__ == "__main__":
    ttt_loop(num_iterations=8, group_size=4, beta=2.0, epsilon=0.125)