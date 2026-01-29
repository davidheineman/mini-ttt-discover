# mini-ttt-discover

A mini version of https://test-time-training.github.io/discover that implements TTT-discover with a constant beta + epsilon-greedy re-use.

Uses Tinker as a backend

### example

```sh
python simple_trainer.py \
    --use-tinker \
    --env erdos \
    --model Qwen/Qwen3-8B \
    --iterations 50 \
    --group-size 8 \
    --groups-per-batch 64 \
    --beta 2.0 \
    --sampler-type greedy \
```