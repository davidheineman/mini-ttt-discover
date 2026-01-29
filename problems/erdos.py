"""
Erdős Minimum Overlap Problem.

Find h: [0,2] → [0,1] minimizing C₅ = max_k ∫ h(x)(1-h(x+k)) dx
Subject to: ∫ h(x) dx = 1, h(x) ∈ [0,1]

Lower C₅ is better. Known bounds: C₅ ≈ 0.380926...
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from simple_problems.base import Problem, ProblemState


@dataclass
class ErdosState(ProblemState):
    """State for Erdős problem."""
    h_values: Optional[np.ndarray] = None
    c5_bound: Optional[float] = None
    
    def __post_init__(self):
        super().__post_init__()
        # Store c5 in metadata for easy access
        if self.c5_bound is not None:
            self.metadata["c5_bound"] = self.c5_bound


class ErdosProblem(Problem):
    """
    Erdős Minimum Overlap Problem.
    
    Args:
        n_points: Discretization points for h function
        mutation_strength: Strength of random mutations
    """
    
    def __init__(self, n_points: int = 200, mutation_strength: float = 0.1):
        self.n_points = n_points
        self.mutation_strength = mutation_strength
    
    @property
    def name(self) -> str:
        return "erdos"
    
    @property
    def maximize(self) -> bool:
        return False  # Lower C5 is better
    
    def create_initial_state(self) -> ErdosState:
        """Create initial state with constant h = 0.5."""
        h = np.ones(self.n_points) * 0.5
        c5, value = self._evaluate_h(h)
        
        return ErdosState(
            id="init",
            value=value,
            h_values=h,
            c5_bound=c5,
        )
    
    def evaluate(self, state: ErdosState) -> tuple[float, dict]:
        """Evaluate state, returns (c5_bound, info)."""
        c5 = self._compute_c5(state.h_values)
        return c5, {"c5_bound": c5, "n_points": len(state.h_values)}
    
    def generate_children(
        self, 
        parent: ErdosState, 
        num_children: int,
    ) -> list[ErdosState]:
        """Generate child states via mutations."""
        children = []
        
        for i in range(num_children):
            # Choose mutation strategy
            strategy = np.random.choice(["mutate", "local_opt", "reinit"], p=[0.6, 0.3, 0.1])
            
            if strategy == "mutate":
                h_new = self._mutate(parent.h_values)
            elif strategy == "local_opt":
                h_new = self._local_optimize(parent.h_values, steps=20)
            else:
                h_new = self._create_random_h()
            
            c5, value = self._evaluate_h(h_new)
            
            child = ErdosState(
                id=f"{parent.id}_c{i}",
                value=value,
                parent_id=parent.id,
                h_values=h_new,
                c5_bound=c5,
            )
            children.append(child)
        
        return children
    
    def format_score(self, state: ErdosState) -> str:
        """Format C5 bound for display."""
        return f"C₅={state.c5_bound:.6f}"
    
    # -------------------------------------------------------------------------
    # Internal methods
    # -------------------------------------------------------------------------
    
    def _compute_c5(self, h_values: np.ndarray) -> float:
        """Compute C5 bound for a given h function (matches verifier logic)."""
        n = len(h_values)
        dx = 2.0 / n
        
        # Normalize to satisfy integral constraint: sum(h) * dx = 1
        # => sum(h) = n / 2
        h = h_values.copy()
        target_sum = n / 2.0
        current_sum = np.sum(h)
        
        if current_sum != target_sum and current_sum > 0:
            h = h * (target_sum / current_sum)
        
        # Compute C5 via correlation
        j = 1.0 - h
        correlation = np.correlate(h, j, mode="full") * dx
        return float(np.max(correlation))
    
    def _evaluate_h(self, h_values: np.ndarray) -> tuple[float, float]:
        """Returns (c5, value) where value = -c5."""
        c5 = self._compute_c5(h_values)
        return c5, self.raw_to_value(c5)
    
    def _normalize_h(self, h: np.ndarray) -> np.ndarray:
        """Ensure h in [0,1]. Verifier handles integral constraint."""
        # Clip to valid range
        h = np.clip(h, 0.0, 1.0)
        # Ensure exact bounds (no floating point overshoot)
        h = np.minimum(h, 1.0)
        h = np.maximum(h, 0.0)
        return h
    
    def _create_random_h(self) -> np.ndarray:
        """Create random h function that satisfies constraints."""
        n = self.n_points
        # Start with values in [0.2, 0.8] to leave room for normalization
        h = 0.2 + 0.6 * np.random.rand(n)
        
        # Normalize to sum = n/2
        target_sum = n / 2.0
        h = h * (target_sum / h.sum())
        
        return np.clip(h, 0.0, 1.0)
    
    def _mutate(self, h_values: np.ndarray) -> np.ndarray:
        """Apply random mutations, ensuring valid result after normalization."""
        n = len(h_values)
        h = h_values + np.random.randn(n) * self.mutation_strength
        h = self._normalize_h(h)
        
        # Ensure normalization won't push values out of [0,1]
        # Scale towards 0.5 if needed
        target_sum = n / 2.0
        current_sum = h.sum()
        if current_sum > 0:
            scale = target_sum / current_sum
            if scale > 1.0 and h.max() * scale > 1.0:
                # Would exceed 1.0, blend toward center
                h = 0.9 * h + 0.1 * 0.5
                current_sum = h.sum()
                scale = target_sum / current_sum
            h = h * scale
        
        return np.clip(h, 0.0, 1.0)
    
    def _local_optimize(self, h_values: np.ndarray, steps: int = 50) -> np.ndarray:
        """Simple gradient-free local optimization."""
        h_best = h_values.copy()
        c5_best = self._compute_c5(h_best)
        
        for _ in range(steps):
            h_candidate = self._mutate(h_best)
            c5_candidate = self._compute_c5(h_candidate)
            
            if c5_candidate < c5_best:
                h_best = h_candidate
                c5_best = c5_candidate
        
        return h_best


# -----------------------------------------------------------------------------
# Verification (optional, for validating solutions)
# -----------------------------------------------------------------------------

def verify_erdos_solution(state: ErdosState) -> bool:
    """Verify an Erdős solution is valid."""
    try:
        from tasks.erdos_min_overlap.verifier import verify_c5_solution
        # Recompute c5 to ensure consistency
        problem = ErdosProblem(n_points=len(state.h_values))
        c5 = problem._compute_c5(state.h_values)
        verify_c5_solution(state.h_values, c5, len(state.h_values))
        return True
    except Exception as e:
        print(f"Verification error: {e}")
        return False
