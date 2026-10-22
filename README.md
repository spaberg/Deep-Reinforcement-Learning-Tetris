# SSY340 Deep Reinforcement Learning Project

The project trains and evaluates Tetris agents with DQN, PPO-clip, or PPO-penalty.
All algorithms use the same board preprocessing, Tetris environment, and shaped
reward calculation, but their learning state and checkpoint formats remain
separate.

## Training

Install the project dependencies with `uv sync`, then select the algorithm:

```powershell
.\.venv\Scripts\python.exe main.py --algorithm dqn --timesteps 1000000
.\.venv\Scripts\python.exe main.py --algorithm clip --timesteps 1000000
.\.venv\Scripts\python.exe main.py --algorithm penalty --timesteps 1000000
```

DQN remains the default when `--algorithm` is omitted. DQN checkpoints use
`artifacts/tetris_dqn_<run>.pt`; PPO-clip and PPO-penalty checkpoints use
`artifacts/tetris_ppo_clip_<run>.zip` and `artifacts/tetris_ppo_penalty_<run>.zip`.
Training result files use the matching
`training_results_<algorithm>_<run>.npz` naming scheme.

To continue training an existing checkpoint, pass it with
`--continue-from`. The `--timesteps` value is the additional training budget,
and the continuation is saved using the next available run number, so the
source checkpoint is not overwritten:

```powershell
.\.venv\Scripts\python.exe main.py `
    --algorithm clip `
    --continue-from artifacts\tetris_ppo_clip_0.zip `
    --timesteps 1000000
```

Use `--algorithm dqn`, `clip`, or `penalty` to match the checkpoint type.
PPO resumes its optimizer and training counters; DQN also resumes its
optimizer, target network, update counter, and exploration value. The DQN
replay buffer is intentionally started empty because it is not stored in the
checkpoint.

`--timesteps` is the shared training budget for all algorithms. It counts
environment transitions, not raw Atari frames or completed episodes. Episode
lengths can therefore increase during training without changing the budget.
PPO rounds the budget up to its rollout size of 1,024 steps.

## Evaluation

Evaluate the latest checkpoint for an algorithm:

```powershell
.\.venv\Scripts\python.exe evaluate.py --algorithm dqn --episodes 100
.\.venv\Scripts\python.exe evaluate.py --algorithm clip --episodes 100
.\.venv\Scripts\python.exe evaluate.py --algorithm penalty --episodes 100
```

Use `--model <run>` or `--checkpoint <path>` to select a specific checkpoint.
The legacy `ppo` CLI value and `tetris_ppo_<run>.zip` files are treated as
PPO-clip for compatibility.

## Plotting

```powershell
.\.venv\Scripts\python.exe plot_results.py artifacts/training_results_dqn_0.npz
```