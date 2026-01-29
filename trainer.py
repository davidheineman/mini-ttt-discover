"""
TTT Trainer with Tinker integration.

Two modes:
1. Simple mode (no Tinker): Uses random mutations for quick testing
2. Tinker mode: Uses LLM generation + policy gradient training

Usage:
    # Simple mode (no LLM)
    python trainer.py --problem erdos --iterations 10
    
    # Tinker mode (requires Tinker service)
    python trainer.py --problem erdos --iterations 10 --use-tinker --model openai/gpt-4
"""
import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from discovery import compute_entropic_advantages
from problems.base import Problem, ProblemState


logger = logging.getLogger(__name__)


# =============================================================================
# State Buffer (ε-greedy sampler)
# =============================================================================

class ProblemStateSampler:
    """ε-greedy sampler that works with ProblemState objects."""
    
    def __init__(self, buffer_size: int = 16, epsilon: float = 0.125):
        self.buffer_size = buffer_size
        self.epsilon = epsilon
        self._states: list[ProblemState] = []
    
    def sample(self) -> ProblemState:
        if not self._states:
            raise ValueError("Buffer empty!")
        if np.random.random() < self.epsilon and len(self._states) > 1:
            return np.random.choice(self._states)
        return self._states[0]
    
    def update(self, new_states: list[ProblemState]):
        self._states.extend(new_states)
        self._states.sort(key=lambda s: s.value, reverse=True)
        self._states = self._states[:self.buffer_size]
    
    def get_best(self) -> ProblemState:
        if not self._states:
            raise ValueError("Buffer empty!")
        return self._states[0]
    
    def __len__(self) -> int:
        return len(self._states)


# =============================================================================
# Training History
# =============================================================================

@dataclass
class TrainingHistory:
    raw_scores_best: list[float]
    raw_scores_mean: list[float]
    advantages: list[np.ndarray]
    
    @staticmethod
    def empty() -> "TrainingHistory":
        return TrainingHistory([], [], [])
    
    def record(self, best: float, mean: float, adv: np.ndarray):
        self.raw_scores_best.append(best)
        self.raw_scores_mean.append(mean)
        self.advantages.append(adv)


# =============================================================================
# Simple Trainer (no Tinker, uses mutations)
# =============================================================================

class SimpleTTTTrainer:
    """TTT trainer using random mutations (no LLM)."""
    
    def __init__(
        self,
        problem: Problem,
        beta: float = 2.0,
        epsilon: float = 0.125,
        buffer_size: int = 16,
        verbose: bool = True,
    ):
        self.problem = problem
        self.beta = beta
        self.epsilon = epsilon
        self.buffer_size = buffer_size
        self.verbose = verbose
        
        self.sampler = ProblemStateSampler(buffer_size=buffer_size, epsilon=epsilon)
        self.history = TrainingHistory.empty()
        self.best_state: Optional[ProblemState] = None
        self.initial_raw_score: Optional[float] = None
    
    def initialize(self):
        initial = self.problem.create_initial_state()
        self.sampler.update([initial])
        self.best_state = initial
        self.initial_raw_score = self.problem.value_to_raw(initial.value)
        
        if self.verbose:
            print("=" * 60)
            print(f"Simple TTT Trainer for {self.problem.name}")
            print(f"β={self.beta}, ε={self.epsilon}, buffer_size={self.buffer_size}")
            print("=" * 60)
            print(f"\nInitial: {self.problem.format_score(initial)}")
    
    def step(self, group_size: int = 8) -> dict:
        t0 = time.time()
        
        parent = self.sampler.sample()
        children = self.problem.generate_children(parent, group_size)
        
        rewards = torch.tensor([c.value for c in children], dtype=torch.float32)
        advantages = compute_entropic_advantages(rewards, self.beta)
        
        improved = [c for c in children if c.value > parent.value]
        if improved:
            self.sampler.update(improved)
        
        for c in children:
            if self.best_state is None or c.value > self.best_state.value:
                self.best_state = c
        
        raw_scores = [self.problem.value_to_raw(c.value) for c in children]
        best_raw = self.problem.value_to_raw(self.best_state.value)
        self.history.record(best_raw, np.mean(raw_scores), advantages.numpy())
        
        return {
            "parent_id": parent.id,
            "parent_score": self.problem.format_score(parent),
            "children_raw": raw_scores,
            "advantages": advantages.numpy(),
            "best_raw": best_raw,
            "buffer_size": len(self.sampler),
            "elapsed": time.time() - t0,
        }
    
    def train(self, num_iterations: int, group_size: int = 8) -> ProblemState:
        self.initialize()
        
        for i in range(num_iterations):
            metrics = self.step(group_size)
            if self.verbose:
                self._print_step(i + 1, num_iterations, metrics)
        
        if self.verbose:
            self._print_summary()
        
        return self.best_state
    
    def _print_step(self, step: int, total: int, metrics: dict):
        raw = metrics["children_raw"]
        adv = metrics["advantages"]
        
        if self.problem.maximize:
            raw_summary = f"max={max(raw):.6f}, mean={np.mean(raw):.6f}"
        else:
            raw_summary = f"min={min(raw):.6f}, mean={np.mean(raw):.6f}"
        
        print(f"\nStep {step}/{total} ({metrics['elapsed']:.2f}s)")
        print(f"  Parent: {metrics['parent_id']} ({metrics['parent_score']})")
        print(f"  Children: {raw_summary}")
        print(f"  Advantages: {adv.round(3)}")
        print(f"  Best: {self.problem.format_score(self.best_state)}")
        print(f"  Buffer: {metrics['buffer_size']}")
    
    def _print_summary(self):
        best_raw = self.problem.value_to_raw(self.best_state.value)
        
        print("\n" + "=" * 60)
        print("FINAL RESULTS")
        print("=" * 60)
        print(f"Best: {self.problem.format_score(self.best_state)}")
        print(f"Best state: {self.best_state.id}")
        
        if self.initial_raw_score is not None:
            if self.problem.maximize:
                pct = 100 * (best_raw - self.initial_raw_score) / (abs(self.initial_raw_score) + 1e-12)
                print(f"Improvement: {self.initial_raw_score:.6f} → {best_raw:.6f} ({pct:+.2f}%)")
            else:
                pct = 100 * (self.initial_raw_score - best_raw) / (abs(self.initial_raw_score) + 1e-12)
                print(f"Improvement: {self.initial_raw_score:.6f} → {best_raw:.6f} ({pct:.2f}% reduction)")


# =============================================================================
# Tinker TTT Trainer (uses LLM + policy gradients)
# =============================================================================

class TinkerTTTTrainer:
    """
    TTT trainer using Tinker for LLM generation and policy gradient training.
    
    This integrates with the tinker_cookbook infrastructure.
    """
    
    def __init__(
        self,
        env: str,
        problem_idx: str = "default",
        model_name: str = "openai/gpt-4",
        lora_rank: int = 32,
        learning_rate: float = 4e-5,
        beta: float = 2.0,
        epsilon: float = 0.125,
        group_size: int = 8,
        groups_per_batch: int = 64,
        num_epochs: int = 50,
        max_tokens: int = 26000,
        temperature: float = 1.0,
        sampler_type: str = "greedy",
        initial_exp_type: str = "random",
        log_path: Optional[str] = None,
        wandb_project: Optional[str] = None,
        base_url: Optional[str] = None,
        verbose: bool = True,
    ):
        self.env = env
        self.problem_idx = problem_idx
        self.model_name = model_name
        self.lora_rank = lora_rank
        self.learning_rate = learning_rate
        self.beta = beta
        self.epsilon = epsilon
        self.group_size = group_size
        self.groups_per_batch = groups_per_batch
        self.num_epochs = num_epochs
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.sampler_type = sampler_type
        self.initial_exp_type = initial_exp_type
        self.log_path = log_path
        self.wandb_project = wandb_project
        self.base_url = base_url
        self.verbose = verbose
    
    async def train(self):
        """Run Tinker training loop."""
        # Import Tinker components
        from tinker_cookbook.recipes.ttt.train import CLIConfig, cli_main
        
        # Build config
        config = CLIConfig(
            model_name=self.model_name,
            lora_rank=self.lora_rank,
            env=self.env,
            problem_idx=self.problem_idx,
            group_size=self.group_size,
            groups_per_batch=self.groups_per_batch,
            learning_rate=self.learning_rate,
            num_epochs=self.num_epochs,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            adv_estimator="entropic",
            adv_estimator_beta=self.beta,
            sampler_type=self.sampler_type,
            initial_exp_type=self.initial_exp_type,
            log_path=self.log_path,
            wandb_project=self.wandb_project,
            base_url=self.base_url,
        )
        
        if self.verbose:
            print("=" * 60)
            print(f"Tinker TTT Trainer for {self.env}")
            print(f"Model: {self.model_name}")
            print(f"β={self.beta}, sampler={self.sampler_type}")
            print(f"group_size={self.group_size}, groups_per_batch={self.groups_per_batch}")
            print("=" * 60)
        
        # Run the Tinker training loop
        await cli_main(config)


# =============================================================================
# Convenience functions
# =============================================================================

def train_simple(
    problem: Problem,
    num_iterations: int = 30,
    group_size: int = 8,
    beta: float = 2.0,
    epsilon: float = 0.125,
    buffer_size: int = 16,
    verbose: bool = True,
) -> tuple[ProblemState, TrainingHistory]:
    """Train using simple mutations (no LLM)."""
    trainer = SimpleTTTTrainer(
        problem=problem,
        beta=beta,
        epsilon=epsilon,
        buffer_size=buffer_size,
        verbose=verbose,
    )
    best = trainer.train(num_iterations, group_size)
    return best, trainer.history


async def train_tinker(
    env: str,
    problem_idx: str = "default",
    model_name: str = "openai/gpt-4",
    num_epochs: int = 50,
    group_size: int = 8,
    groups_per_batch: int = 64,
    beta: float = 2.0,
    learning_rate: float = 4e-5,
    sampler_type: str = "greedy",
    initial_exp_type: str = "random",
    log_path: Optional[str] = None,
    wandb_project: Optional[str] = None,
    base_url: Optional[str] = None,
    verbose: bool = True,
):
    """Train using Tinker (LLM + policy gradients)."""
    trainer = TinkerTTTTrainer(
        env=env,
        problem_idx=problem_idx,
        model_name=model_name,
        num_epochs=num_epochs,
        group_size=group_size,
        groups_per_batch=groups_per_batch,
        beta=beta,
        learning_rate=learning_rate,
        sampler_type=sampler_type,
        initial_exp_type=initial_exp_type,
        log_path=log_path,
        wandb_project=wandb_project,
        base_url=base_url,
        verbose=verbose,
    )
    await trainer.train()


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="TTT Trainer")
    
    # Mode selection
    parser.add_argument("--use-tinker", action="store_true",
                        help="Use Tinker for LLM generation (requires Tinker service)")
    
    # Problem selection
    parser.add_argument("--problem", type=str, default="erdos",
                        choices=["erdos"], help="Problem to solve (simple mode)")
    parser.add_argument("--env", type=str, default="erdos",
                        choices=["erdos", "ac1", "ac2", "cp", "denoising", "trimul"],
                        help="Environment (Tinker mode)")
    parser.add_argument("--problem-idx", type=str, default="default",
                        help="Problem index (Tinker mode)")
    
    # Training params
    parser.add_argument("--iterations", type=int, default=30,
                        help="Iterations (simple mode) or epochs (Tinker mode)")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--groups-per-batch", type=int, default=64,
                        help="Groups per batch (Tinker mode)")
    parser.add_argument("--beta", type=float, default=2.0,
                        help="Entropic advantage β")
    parser.add_argument("--epsilon", type=float, default=0.125,
                        help="ε-greedy exploration (simple mode)")
    parser.add_argument("--buffer-size", type=int, default=16,
                        help="State buffer size (simple mode)")
    parser.add_argument("--learning-rate", type=float, default=4e-5,
                        help="Learning rate (Tinker mode)")
    
    # Tinker-specific
    parser.add_argument("--model", type=str, default="openai/gpt-4",
                        help="Model name (Tinker mode)")
    parser.add_argument("--sampler-type", type=str, default="greedy",
                        choices=["greedy", "puct", "fixed"])
    parser.add_argument("--initial-exp-type", type=str, default="random",
                        choices=["random", "best_available", "none"])
    parser.add_argument("--log-path", type=str, default=None)
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None,
                        help="Tinker service URL")
    
    # Problem-specific
    parser.add_argument("--n-points", type=int, default=200,
                        help="Discretization points (Erdős)")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    if args.use_tinker:
        # Tinker mode: use LLM + policy gradients
        print("Running in Tinker mode (LLM + policy gradients)")
        asyncio.run(train_tinker(
            env=args.env,
            problem_idx=args.problem_idx,
            model_name=args.model,
            num_epochs=args.iterations,
            group_size=args.group_size,
            groups_per_batch=args.groups_per_batch,
            beta=args.beta,
            learning_rate=args.learning_rate,
            sampler_type=args.sampler_type,
            initial_exp_type=args.initial_exp_type,
            log_path=args.log_path,
            wandb_project=args.wandb_project,
            base_url=args.base_url,
        ))
    else:
        # Simple mode: use mutations
        print("Running in Simple mode (random mutations, no LLM)")
        
        if args.problem == "erdos":
            from problems.erdos import ErdosProblem
            problem = ErdosProblem(n_points=args.n_points)
        else:
            raise ValueError(f"Unknown problem: {args.problem}")
        
        best_state, history = train_simple(
            problem=problem,
            num_iterations=args.iterations,
            group_size=args.group_size,
            beta=args.beta,
            epsilon=args.epsilon,
            buffer_size=args.buffer_size,
        )
        
        # Verify if possible
        if args.problem == "erdos":
            from problems.erdos import verify_erdos_solution
            if verify_erdos_solution(best_state):
                print(f"\n✓ Solution verified")
            else:
                print(f"\n✗ Verification failed")
