"""
Training loop for the PPO algorithm.
Input:
    --num-env: number of parallel run environments
    --episodes: number of total episodes. epoch is calculated by episodes / num-env
    --ckpt-dir: where the policy checkpoint will be stored
    --run-dir: storing metrics to the tensorboard
    --solver-ckpt: checkpoint path for the oracle solver
    --user-learning: boolean, default true, if false then embedding is never learned (skip the epoch=10 embedding learning and they remain random); the embedding masks are never used.

Training loop:
    Set aside evaluation environment of 1024 env, the same set is used for every evaluation. Evaluation steps are rolled out with argmax. Evaluate every 5 epochs.
    1. when epoch <= 10: mask is disabled, interaction history stored for policy cloning.
    2. Start with random embedding vector for each user; at epoch = 10, learn user-level flexibility embedding; after 10 epochs start applying masks across 16 action space based on cached csv query. The following epochs masked actions are viewed as infeasible and corresponding logits set to -infty.
    3. Starting value net lr = 5e-4, ending value net lr = 1e-5; linear decay across epochs; value update epoch = 20
    4. Starting polic net lr = 1e-4, ending policy net lr = 5e-6; linear decay across epochs; policy update epochs = 5
    5. embedding update epoch = 30 with suitable learning rate.
    6. Store checkpoint every 10 epochs

Reporting Metric:
    1. Value Loss by training epoch
    2. Policy Loss by training epoch
    3. KL Divergence by training epoch
    4. Clipping Rate by training epoch
    5. Average routing cost by training epoch
    6. Average improvement by training epoch
    7. Average routing cost by evaluation
    8. Average improvement by evaluation
    9. Average improvement when possible to slack to no-op
        i.e. when improvement is negative compared with no-operations, then it can slack to no-operations, ensureing the improvement under policy is always nonnegative.

"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from request_env import DVRPEnv
from ppo_scheduler import PPOAgent
from user_embedding import EmbeddingFFN, OnlineTravelerDataset, likelihood_loss

# Action index -> (pickup_shift, dropoff_shift)
ACTION_SPACE_MAP = [
    (-30, 0), (-30, 10), (-30, 20), (-30, 30),
    (-20, 0), (-20, 10), (-20, 20), (-20, 30),
    (-10, 0), (-10, 10), (-10, 20), (-10, 30),
    (0, 0),   (0, 10),   (0, 20),   (0, 30),
]

FLEXIBILITY_PERSONALITIES = [
    "flexible for late dropoff, but inflexible for early pickup",
    "flexible for early pickup, but inflexible for late dropoff",
    "inflexible for any schedule changes",
    "flexible for both early pickup and late dropoff",
]

WARMUP_EPOCHS = 10      # epochs run without masks; embedding learned at this epoch
EMBED_SUB_EPOCHS = 30   # inner epochs of the one-shot embedding fit


def get_masks(env, user_ids, target_flexs, device):
    """
    Build the (batch, 16) action mask for the current step. For each environment
    we take the predicted flexibility personality, then look up in the env's
    decision table which of the 16 shift actions that personality would accept.
    Action 12 (the no-op (0, 0)) is always kept feasible.
    """
    batch_size = target_flexs.shape[0]
    masks = torch.ones((batch_size, 16), dtype=torch.float32, device=device)
    for env_i in range(batch_size):
        u_id = int(user_ids[env_i])
        user_meta = env.pending_requests["trip_metadata"][env_i][u_id]
        flex_idx = target_flexs[env_i].item()
        base_key = (u_id, str(user_meta["trip_purpose"]).strip(),
                    str(user_meta["departure_location"]).strip(),
                    str(user_meta["arrival_location"]).strip())
        action_mask = []
        for pickup_shift, dropoff_shift in ACTION_SPACE_MAP:
            key = base_key + (abs(pickup_shift), abs(dropoff_shift))
            # decision_lookup[key] = [observed, [per-personality decisions]]
            decision = env.decision_lookup[key][1][flex_idx]
            action_mask.append(1.0 if decision else 0.0)
        masks[env_i] = torch.tensor(action_mask, device=device, dtype=torch.float32)
    masks[:, 12] = 1.0  # no-op always allowed
    return masks


@torch.no_grad()
def evaluate_heldout(agent, embedding_model, eval_env, num_customers, eval_seed, device, use_masks):
    """
    Greedy (argmax) rollout on a fixed held-out set — exactly how the policy is
    deployed. The same eval_seed gives identical instances every call, so the
    curve reflects the policy, not instance luck. RNG state is snapshotted and
    restored so the fixed-seed reset does not perturb the training stream.

    Returns (imp, imp_noop, acc, avg_route).
    """
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    agent.policy.eval()
    embedding_model.eval()

    num_envs = eval_env.batch_size
    obs, _ = eval_env.reset(seed=eval_seed)
    baseline_cost = eval_env._evaluate_costs(eval_env.pending_requests)  # (B,)

    rewards, accepts = [], []
    for step in range(num_customers):
        user_ids = np.full(num_envs, step + 1)
        proba = embedding_model(torch.full((num_envs,), step, dtype=torch.long, device=device))
        logits, _ = agent.policy.get_logits_and_value(obs, proba)
        if use_masks:
            masks = get_masks(eval_env, user_ids, proba.argmax(dim=1), device)
            logits = logits.float().masked_fill(masks == 0, float("-inf"))
        action = logits.argmax(dim=1)
        obs, reward, accepted, done, _ = eval_env.step(action)
        rewards.append(reward)
        accepts.append(accepted)

    final_signed = torch.stack(rewards).sum(dim=0).cpu().numpy()  # = -route cost
    base = baseline_cost.cpu().numpy()
    imp_vec = (final_signed + base) / base
    imp = float(np.mean(imp_vec))
    imp_noop = float(np.mean(np.clip(imp_vec, 0.0, None)))
    acc = float((torch.stack(accepts).sum(dim=0) / num_customers).mean().item())
    avg_route = float(final_signed.mean())

    agent.policy.train()
    embedding_model.eval()
    np.random.set_state(np_state)
    torch.set_rng_state(torch_state)
    return imp, imp_noop, acc, avg_route


def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def train(num_episodes, num_customers, num_envs, ckpt_dir, run_dir, device, seed,
          solver_ckpt, user_learning, gamma=1.0, gae_lambda=0.0, batch_size=4096,
          eval_envs=1024, eval_seed=2024):
    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    Path(run_dir).mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    decisions_path = str(Path(__file__).with_name("traveler_decisions_augmented.csv"))
    num_epochs = max(1, num_episodes // num_envs)

    # --- Environments: one for rollout, one fixed held-out set for evaluation ---
    env = DVRPEnv(num_customers=num_customers, batch_size=num_envs, device=device,
                  traveler_decisions_path=decisions_path, model_path=solver_ckpt)
    eval_env = DVRPEnv(num_customers=num_customers, batch_size=eval_envs, device=device,
                       traveler_decisions_path=decisions_path, model_path=solver_ckpt)

    # --- Agent: Gaussian-kernel travel-time adjacency for the GCN ---
    tt_matrix = env.data_generator.generator.travel_time_matrix.to(device)
    sigma = tt_matrix[tt_matrix > 0].median()
    tt_matrix = torch.exp(-tt_matrix ** 2 / sigma ** 2)
    agent = PPOAgent(
        travel_time_matrix=tt_matrix, gcn_hidden=128, gcn_out=32, time_embed_dim=8,
        time_vocab_size=125, transformer_embed_dim=128, action_dim=16, hidden_dim=512,
        user_embed_dim=4, policy_lr=1e-4, value_lr=5e-4, gamma=gamma, gae_lambda=gae_lambda,
        device=device, entropy_coef=0.01, clip_epsilon=0.2,
    )

    # --- User flexibility embedding: random until the epoch-10 fit ---
    embedding_model = EmbeddingFFN(num_entities=30, embed_dim=64, hidden_dim=128, output_dim=4).to(device)
    embedding_model.eval()

    online_data = deque(maxlen=10_000_000)
    writer = SummaryWriter(log_dir=run_dir)

    print("Starting training loop...")
    for epoch in range(1, num_epochs + 1):
        # Linear LR decay across epochs (frac: 0 at first epoch -> 1 at last).
        frac = (epoch - 1) / max(num_epochs - 1, 1)
        set_lr(agent.value_optimizer, 5e-4 + (1e-5 - 5e-4) * frac)
        set_lr(agent.policy_optimizer, 1e-4 + (5e-6 - 1e-4) * frac)

        # Masks only after warmup, and only when user-learning is enabled.
        use_masks = user_learning and epoch > WARMUP_EPOCHS

        obs, _ = env.reset()
        baseline_cost = env._evaluate_costs(env.pending_requests).cpu().numpy()
        rl_reward, acceptance = [], []

        for step in tqdm(range(num_customers), desc=f"Epoch {epoch}/{num_epochs}", unit="step"):
            user_ids = np.full(num_envs, step + 1)
            with torch.no_grad():
                # Per-step user flexibility distribution: argmax -> mask,
                # and the 4-dim vector itself is concatenated into the PPO state.
                pred_proba = embedding_model(torch.full((num_envs,), step, dtype=torch.long, device=device))
                target_flexs = torch.distributions.Categorical(probs=pred_proba).sample()

            if use_masks:
                masks = get_masks(env, user_ids, target_flexs, device)
                action = agent.select_action_batch(obs, pred_proba, masks=masks, epsilon=0.0)
            else:
                action = agent.select_action_batch(obs, pred_proba, masks=None, epsilon=1.0)

            obs, reward, accepted, done, _ = env.step(action)
            agent.store_rewards_batch(rewards=reward, dones=done)
            rl_reward.append(reward)
            acceptance.append(accepted)

            # Interaction history for the embedding fit / policy cloning.
            for b in range(num_envs):
                meta = env.pending_requests["trip_metadata"][b].get(int(user_ids[b]))
                online_data.append({
                    "traveler_id": int(user_ids[b]),
                    "action": int(action[b]),
                    "accepted": int(accepted[b]),
                    "trip_purpose": meta["trip_purpose"],
                    "departure_location": meta["departure_location"],
                    "arrival_location": meta["arrival_location"],
                    "departure_time_window": meta["departure_time_window"],
                    "arrival_time_window": meta["arrival_time_window"],
                })

        # --- Training-epoch metrics (sum of telescoping rewards = -route cost) ---
        final_cost = np.stack([r.cpu().numpy() for r in rl_reward]).sum(axis=0)
        avg_route = final_cost.sum() / num_envs
        imp = float(np.mean((final_cost + baseline_cost) / baseline_cost))
        acc = float(np.mean(np.stack([a.cpu().numpy() for a in acceptance]).sum(axis=0) / num_customers))
        print(f"[Train] imp={imp:.4f} acc={acc:.4f} avg_route={avg_route:.3f}")
        writer.add_scalar("stats/avg_route", avg_route, epoch)
        writer.add_scalar("stats/improvement", imp * 100, epoch)
        writer.add_scalar("stats/acceptance", acc * 100, epoch)

        # --- PPO update ---
        stats = agent.update(num_value_epochs=20, num_policy_epochs=5,
                             batch_size=batch_size, num_envs=num_envs, num_steps=num_customers)
        if stats:
            writer.add_scalar("loss/policy", stats["policy_loss"], epoch)
            writer.add_scalar("loss/value", stats["value_loss"], epoch)
            writer.add_scalar("stats/kl_divergence", stats["kl_divergence"], epoch)
            writer.add_scalar("stats/clipped_frac", stats["clipped_frac"], epoch)

        # --- One-shot embedding fit at the warmup boundary ---
        if user_learning and epoch == WARMUP_EPOCHS and len(online_data) > 0:
            print(f"\n[Embedding] Fitting on {len(online_data)} samples...")
            df_online = pd.DataFrame(list(online_data)).sample(frac=1).reset_index(drop=True)
            split = int(0.9 * len(df_online))
            ds_train = OnlineTravelerDataset(df_online.iloc[:split], FLEXIBILITY_PERSONALITIES, ACTION_SPACE_MAP)
            ds_eval = OnlineTravelerDataset(df_online.iloc[split:], FLEXIBILITY_PERSONALITIES, ACTION_SPACE_MAP)
            loader_train = DataLoader(ds_train, batch_size=4096, shuffle=True)
            loader_eval = DataLoader(ds_eval, batch_size=4096, shuffle=False)
            emb_optimizer = optim.Adam(embedding_model.parameters(), lr=5e-4)

            for sub_epoch in range(EMBED_SUB_EPOCHS):
                embedding_model.train()
                for entity_ids, _, ind_matrix, _ in loader_train:
                    entity_ids, ind_matrix = entity_ids.to(device), ind_matrix.to(device)
                    emb_optimizer.zero_grad()
                    pred_proba = embedding_model(entity_ids)
                    loss = likelihood_loss(embedding_model.get_embed(), pred_proba, ind_matrix)
                    loss.backward()
                    emb_optimizer.step()
                if sub_epoch % 10 == 0:
                    embedding_model.eval()
                    eval_loss = 0.0
                    for entity_ids, _, ind_matrix, _ in loader_eval:
                        entity_ids, ind_matrix = entity_ids.to(device), ind_matrix.to(device)
                        with torch.no_grad():
                            pred_proba = embedding_model(entity_ids)
                            eval_loss += likelihood_loss(embedding_model.get_embed(), pred_proba, ind_matrix).item()
                    print(f"  SubEpoch {sub_epoch}: Eval Loss={eval_loss:.4f}")
            embedding_model.eval()

        # --- Held-out evaluation every 5 epochs (argmax decode) ---
        if epoch % 5 == 0:
            eval_imp, eval_imp_noop, eval_acc, eval_avg_route = evaluate_heldout(
                agent, embedding_model, eval_env, num_customers, eval_seed, device, use_masks)
            print(f"[Eval] imp={eval_imp:.4f} imp_noop={eval_imp_noop:.4f} "
                  f"acc={eval_acc:.4f} avg_route={eval_avg_route:.3f}")
            writer.add_scalar("eval/improvement", eval_imp * 100, epoch)
            writer.add_scalar("eval/improvement_noop_fallback", eval_imp_noop * 100, epoch)
            writer.add_scalar("eval/avg_route", eval_avg_route, epoch)

        # --- Checkpoint every 10 epochs ---
        if epoch % 10 == 0:
            agent.save(str(ckpt_path / f"policy_ep{epoch}.pt"))
            torch.save(embedding_model.state_dict(), str(ckpt_path / f"embedding_ep{epoch}.pt"))

    print("Training Complete.")
    agent.save(str(ckpt_path / "policy_final.pt"))
    torch.save(embedding_model.state_dict(), str(ckpt_path / "embedding_final.pt"))
    writer.close()


def main():
    parser = argparse.ArgumentParser(description="Train PPO Agent for DVRP-TW")
    parser.add_argument("--num-env", dest="num_envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=320)
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints/train_test")
    parser.add_argument("--run-dir", type=str, default="./runs/train_test")
    parser.add_argument("--solver-ckpt", type=str, default="./checkpoints/refined/best.pt")
    parser.add_argument("--user-learning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--customers", type=int, default=30)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        num_episodes=args.episodes,
        num_customers=args.customers,
        num_envs=args.num_envs,
        ckpt_dir=args.ckpt_dir,
        run_dir=args.run_dir,
        device=args.device,
        seed=args.seed,
        solver_ckpt=args.solver_ckpt,
        user_learning=args.user_learning,
    )


if __name__ == "__main__":
    main()
