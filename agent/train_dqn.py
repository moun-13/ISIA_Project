"""Train the ISIA DQN agent on precomputed signature-inspection episodes."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from agent.dqn_agent import DQNAgent
from agent.replay_buffer import ReplayBuffer
from environment.signature_inspection_env import SignatureInspectionEnv


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_python_scalar(value):
    return value.item() if hasattr(value, "item") else value


def load_episodes(npz_path: Path) -> list[dict]:
    """Convert the saved NPZ arrays into the list-of-dicts expected by the env."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Episode file not found: {npz_path}")

    with np.load(npz_path, allow_pickle=True) as data:
        required = {"distances", "valid_regions", "labels", "writer_ids", "filenames"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"Missing arrays in {npz_path.name}: {sorted(missing)}")

        distances = np.asarray(data["distances"], dtype=np.float32)
        valid_regions = np.asarray(data["valid_regions"], dtype=bool)
        labels = np.asarray(data["labels"], dtype=np.int64)
        writer_ids = data["writer_ids"]
        filenames = data["filenames"]

    n = len(labels)
    if distances.shape != (n, 16):
        raise ValueError(f"Expected distances shape {(n, 16)}, got {distances.shape}")
    if valid_regions.shape != (n, 16):
        raise ValueError(
            f"Expected valid_regions shape {(n, 16)}, got {valid_regions.shape}"
        )
    if len(writer_ids) != n or len(filenames) != n:
        raise ValueError("Episode metadata arrays do not match labels length.")
    if not np.isfinite(distances).all():
        raise ValueError(f"Non-finite distances found in {npz_path.name}")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be 0 (forged) or 1 (genuine).")
    if not valid_regions.any(axis=1).all():
        raise ValueError("At least one episode has no informative region.")

    episodes = []
    for i in range(n):
        writer_id = _to_python_scalar(writer_ids[i])
        filename = _to_python_scalar(filenames[i])
        if isinstance(filename, bytes):
            filename = filename.decode("utf-8", errors="replace")

        episodes.append(
            {
                "distances": distances[i].copy(),
                "valid_regions": valid_regions[i].copy(),
                "label": int(labels[i]),
                "writer_id": writer_id,
                "filename": str(filename),
            }
        )

    return episodes


def evaluate_agent(
    agent: DQNAgent,
    episodes: list[dict],
    min_inspections: int,
    inspect_cost: float,
) -> dict[str, float]:
    """Evaluate deterministically; no epsilon exploration or parameter updates."""
    env = SignatureInspectionEnv(
        episodes,
        min_inspections=min_inspections,
        inspect_cost=inspect_cost,
    )

    y_true: list[int] = []
    y_pred: list[int] = []
    inspections: list[int] = []
    episode_returns: list[float] = []

    for episode_index in range(len(episodes)):
        state, _ = env.reset(options={"episode_index": episode_index})
        total_reward = 0.0
        finished = False

        # At most 16 region inspections followed by one final decision.
        for _ in range(17):
            action = agent.select_action(state, explore=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            state = next_state

            if terminated or truncated:
                if info["prediction"] is None:
                    raise RuntimeError("Environment ended without a final prediction.")
                y_true.append(int(info["label"]))
                y_pred.append(int(info["prediction"]))
                inspections.append(int(info["inspected_regions"]))
                episode_returns.append(total_reward)
                finished = True
                break

        if not finished:
            raise RuntimeError(
                f"Episode {episode_index} did not terminate within 17 actions."
            )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mean_inspections": float(np.mean(inspections)),
        "mean_return": float(np.mean(episode_returns)),
    }


def save_history(history: list[dict], csv_path: Path) -> None:
    if not history:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the ISIA DQN agent.")
    parser.add_argument(
        "--episodes-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/ISIA_Project/data/rl_episodes"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/ISIA_Project/checkpoints/dqn"),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-capacity", type=int, default=50000)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=0.99)
    # Slower decay preserves exploration across several passes through this dataset.
    parser.add_argument("--epsilon-decay", type=float, default=0.99998)
    parser.add_argument("--train-every", type=int, default=4,
                        help="Perform one gradient update every N environment steps.")
    parser.add_argument("--min-inspections", type=int, default=3)
    parser.add_argument("--inspect-cost", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if (args.epochs <= 0 or args.batch_size <= 0 or args.patience <= 0
            or args.train_every <= 0):
        raise ValueError("epochs, batch-size, patience and train-every must be positive.")

    set_seeds(args.seed)

    print("===== LOADING EPISODES =====")
    train_episodes = load_episodes(args.episodes_dir / "train_episodes.npz")
    validation_episodes = load_episodes(
        args.episodes_dir / "validation_episodes.npz"
    )
    print(f"Train episodes: {len(train_episodes)}")
    print(f"Validation episodes: {len(validation_episodes)}")

    train_env = SignatureInspectionEnv(
        train_episodes,
        min_inspections=args.min_inspections,
        inspect_cost=args.inspect_cost,
    )

    agent = DQNAgent(
        state_dim=48,
        action_dim=18,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        epsilon_decay=args.epsilon_decay,
        min_inspections=args.min_inspections,
    )
    replay_buffer = ReplayBuffer(capacity=args.buffer_capacity)

    print("\n===== TRAINING CONFIGURATION =====")
    print(f"Device: {agent.device}")
    if agent.device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Epochs: {args.epochs} | Batch size: {args.batch_size}")
    print(f"Gradient update every {args.train_every} environment steps")
    print(f"Replay buffer capacity: {args.buffer_capacity}")
    print(f"Initial epsilon: {agent.epsilon:.4f}")
    print(f"Epsilon decay per action: {args.epsilon_decay}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint = args.output_dir / "best_dqn_agent.pth"
    latest_checkpoint = args.output_dir / "latest_dqn_agent.pth"
    history_path = args.output_dir / "training_history.csv"
    summary_path = args.output_dir / "training_summary.json"

    history: list[dict] = []
    best_balanced_accuracy = -1.0
    best_mean_inspections = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    global_step = 0

    print("\n===== STARTING TRAINING =====")
    for epoch in range(1, args.epochs + 1):
        epoch_rewards: list[float] = []
        epoch_losses: list[float] = []
        epoch_steps = 0

        # Each training episode is visited once per epoch, in a new random order.
        for episode_index in np.random.permutation(len(train_episodes)):
            state, _ = train_env.reset(
                options={"episode_index": int(episode_index)}
            )
            total_reward = 0.0
            finished = False

            for _ in range(17):
                action = agent.select_action(state, explore=True)
                next_state, reward, terminated, truncated, _ = train_env.step(action)
                done = bool(terminated or truncated)

                replay_buffer.add(
                    state,
                    action,
                    reward,
                    next_state,
                    done,
                )

                global_step += 1
                if global_step % args.train_every == 0:
                    loss = agent.optimize(replay_buffer, batch_size=args.batch_size)
                    if loss is not None:
                        epoch_losses.append(float(loss))

                state = next_state
                total_reward += float(reward)
                epoch_steps += 1

                if done:
                    finished = True
                    break

            if not finished:
                raise RuntimeError(
                    f"Training episode {episode_index} did not terminate within 17 actions."
                )
            epoch_rewards.append(total_reward)

        validation = evaluate_agent(
            agent,
            validation_episodes,
            min_inspections=args.min_inspections,
            inspect_cost=args.inspect_cost,
        )

        mean_train_reward = float(np.mean(epoch_rewards))
        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")

        row = {
            "epoch": epoch,
            "train_mean_reward": mean_train_reward,
            "train_mean_loss": mean_loss,
            "validation_accuracy": validation["accuracy"],
            "validation_balanced_accuracy": validation["balanced_accuracy"],
            "validation_precision": validation["precision"],
            "validation_recall": validation["recall"],
            "validation_f1": validation["f1"],
            "validation_mean_inspections": validation["mean_inspections"],
            "validation_mean_return": validation["mean_return"],
            "epsilon": float(agent.epsilon),
            "replay_buffer_size": len(replay_buffer),
            "training_steps": epoch_steps,
        }
        history.append(row)
        save_history(history, history_path)
        agent.save(latest_checkpoint)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train reward={mean_train_reward:.4f} | "
            f"loss={mean_loss:.5f} | "
            f"val acc={validation['accuracy']:.4f} | "
            f"val balanced acc={validation['balanced_accuracy']:.4f} | "
            f"val F1={validation['f1']:.4f} | "
            f"mean inspections={validation['mean_inspections']:.2f} | "
            f"epsilon={agent.epsilon:.4f}"
        )

        score = validation["balanced_accuracy"]
        fewer_inspections = (
            abs(score - best_balanced_accuracy) <= 1e-8
            and validation["mean_inspections"] < best_mean_inspections
        )
        improved = score > best_balanced_accuracy + 1e-8 or fewer_inspections

        if improved:
            best_balanced_accuracy = score
            best_mean_inspections = validation["mean_inspections"]
            best_epoch = epoch
            epochs_without_improvement = 0
            agent.save(best_checkpoint)
            print(f"  -> Best checkpoint saved: {best_checkpoint}")
        else:
            epochs_without_improvement += 1

        summary = {
            "best_epoch": best_epoch,
            "best_validation_balanced_accuracy": best_balanced_accuracy,
            "best_validation_mean_inspections": best_mean_inspections,
            "best_checkpoint": str(best_checkpoint),
            "latest_checkpoint": str(latest_checkpoint),
            "history_csv": str(history_path),
            "seed": args.seed,
        }
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

        if epochs_without_improvement >= args.patience:
            print(
                f"Early stopping: no validation improvement for {args.patience} epochs."
            )
            break

    print("\n===== TRAINING FINISHED =====")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation balanced accuracy: {best_balanced_accuracy:.4f}")
    print(f"Mean inspections at best epoch: {best_mean_inspections:.2f}")
    print(f"Best checkpoint: {best_checkpoint}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()
