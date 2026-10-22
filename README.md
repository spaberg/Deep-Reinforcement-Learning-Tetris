# SSY340 Deep Reinforcement Learning Project

The project trains and evaluates Tetris agents with either DQN or PPO. Both
algorithms use the same board preprocessing, Tetris environment, and shaped
reward calculation, but their learning state and checkpoint formats remain
separate.

## Training

Install the project dependencies with `uv sync`, then select the algorithm:

```powershell
.\.venv\Scripts\python.exe main.py --algorithm dqn --timesteps 1000000
.\.venv\Scripts\python.exe main.py --algorithm ppo --timesteps 1000000
```

DQN remains the default when `--algorithm` is omitted. DQN checkpoints use
`artifacts/tetris_dqn_<run>.pt`; PPO checkpoints use
`artifacts/tetris_ppo_<run>.zip`. Training result files use the matching
`training_results_<algorithm>_<run>.npz` naming scheme.

`--timesteps` is the shared training budget for both algorithms. It counts
environment transitions, not raw Atari frames or completed episodes. Episode
lengths can therefore increase during training without changing the budget.
PPO rounds the budget up to its rollout size of 1,024 steps.

## Evaluation

Evaluate the latest checkpoint for an algorithm:

```powershell
.\.venv\Scripts\python.exe evaluate.py --algorithm dqn --episodes 100
.\.venv\Scripts\python.exe evaluate.py --algorithm ppo --episodes 100
```

Use `--model <run>` or `--checkpoint <path>` to select a specific checkpoint.
Existing DQN checkpoints created before the algorithm selector was added remain
loadable as DQN checkpoints.

## Plotting

```powershell
.\.venv\Scripts\python.exe plot_results.py artifacts/training_results_dqn_0.npz
```