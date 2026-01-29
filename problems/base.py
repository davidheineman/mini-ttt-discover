"""Base interface for problems."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
import numpy as np


@dataclass
class ProblemState:
    """
    Base state for any problem.
    
    Subclass this to add problem-specific fields (e.g., construction, code).
    """
    id: str
    value: float  # Higher is better (reward signal)
    parent_id: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class Problem(ABC):
    """
    Abstract base class for problems.
    
    To create a new problem:
    1. Subclass ProblemState with problem-specific fields
    2. Subclass Problem and implement all abstract methods
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Problem name for logging."""
        pass
    
    @property
    @abstractmethod
    def maximize(self) -> bool:
        """True if higher raw scores are better, False if lower is better."""
        pass
    
    @abstractmethod
    def create_initial_state(self) -> ProblemState:
        """Create an initial state to start search from."""
        pass
    
    @abstractmethod
    def evaluate(self, state: ProblemState) -> tuple[float, dict]:
        """
        Evaluate a state.
        
        Returns:
            (raw_score, info_dict) where raw_score is the problem-specific metric
        """
        pass
    
    @abstractmethod
    def generate_children(
        self, 
        parent: ProblemState, 
        num_children: int,
    ) -> list[ProblemState]:
        """
        Generate child states from a parent.
        
        In a real TTT setup, this would involve LLM code generation.
        For simple demos, this can be mutations/perturbations.
        """
        pass
    
    def raw_to_value(self, raw_score: float) -> float:
        """
        Convert raw score to value (higher = better).
        
        Default: negate if minimize, identity if maximize.
        """
        return raw_score if self.maximize else -raw_score
    
    def value_to_raw(self, value: float) -> float:
        """Convert value back to raw score."""
        return value if self.maximize else -value
    
    def format_score(self, state: ProblemState) -> str:
        """Format score for display."""
        raw = self.value_to_raw(state.value)
        return f"{raw:.6f}"
