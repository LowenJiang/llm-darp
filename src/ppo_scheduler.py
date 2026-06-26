"""
PPO scheduler for DVRP-TW time-window perturbation.

State construction (how requests become a state vector fed to the MLP heads):
  1. The environment hands the agent a tensor `states` of shape (B, num_users, 6).
     Rows 0..i are *realized* requests (origin/dest h3 + pickup/dropoff time
     windows); row i is the current incoming request; later rows are zero.
  2. GCN(travel_time_matrix) embeds each origin/dest node; two time-embedding
     tables embed the four time-window bounds. Per request these are projected
     into one spatiotemporal token of width D (`_embed_trips`).
  3. A TransformerEncoder mixes the tokens. From its output we take:
       - global_state = mean over all tokens                (context of the route)
       - query_token  = the token of the current request i  (the request to schedule)
  4. The current user's predicted flexibility distribution (4-dim, from the user
     embedding) is concatenated ONLY to the incoming request's representation:
       state_for_mlp = concat(global_state, query_token, user_proba)   -> (B, 2D+4)
     The fixed/realized tokens are left untouched. This vector is what the policy
     and value MLPs consume.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


# ==============================================================================
#   ENCODING BLOCK
# ==============================================================================

class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, travel_time_matrix):
        super().__init__()
        self.register_buffer("travel_time_matrix", travel_time_matrix)
        self.register_buffer("travel_time_matrix_norm", self.normalize_adj(travel_time_matrix))
        self.gc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.gc2 = nn.Linear(hidden_dim, out_dim, bias=False)

    def normalize_adj(self, A):
        I = torch.eye(A.size(0), device=A.device)
        A_hat = A + I
        deg = A_hat.sum(1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
        D_inv_sqrt = torch.diag(deg_inv_sqrt)
        return D_inv_sqrt @ A_hat @ D_inv_sqrt

    def forward(self, X):
        h = torch.relu(self.travel_time_matrix_norm @ self.gc1(X))
        h = self.travel_time_matrix_norm @ self.gc2(h)
        return h


class TripRequestEmbeddingModel(nn.Module):
    """Encodes (B, num_users, 6) requests into a global context + current-request token."""

    def __init__(
        self,
        travel_time_matrix,
        num_users=30,
        gcn_hidden=32,
        gcn_out=32,
        time_embed_dim=16,
        time_vocab_size=20,
        num_heads=4,
        num_layers=3,
        transformer_embed_dim=80,
    ):
        super().__init__()
        num_nodes = travel_time_matrix.shape[0]
        self.num_users = num_users
        self.time_vocab_size = time_vocab_size
        self.transformer_embed_dim = transformer_embed_dim

        self.register_buffer("node_features", torch.eye(num_nodes))
        self.gcn = GCN(num_nodes, gcn_hidden, gcn_out, travel_time_matrix)

        self.pickup_embed = nn.Embedding(time_vocab_size, time_embed_dim)
        self.dropoff_embed = nn.Embedding(time_vocab_size, time_embed_dim)

        trip_raw_dim = gcn_out * 2 + time_embed_dim * 4
        self.project = nn.Linear(trip_raw_dim, transformer_embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_embed_dim,
            nhead=num_heads,
            dim_feedforward=transformer_embed_dim * 4,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

    def _embed_trips(self, trip_data):
        """trip_data: (B, K, 6) -> (B, K, D) spatiotemporal tokens."""
        node_emb = self.gcn(self.node_features)  # (N, gcn_out)

        origin_idx = trip_data[..., 0].long()
        dest_idx = trip_data[..., 3].long()
        max_idx = self.time_vocab_size - 1
        pickup_tw_early = torch.clamp((trip_data[..., 1].long() - 7 * 60) // 5, 0, max_idx)
        pickup_tw_late = torch.clamp((trip_data[..., 2].long() - 7 * 60) // 5, 0, max_idx)
        drop_tw_early = torch.clamp((trip_data[..., 4].long() - 7 * 60) // 5, 0, max_idx)
        drop_tw_late = torch.clamp((trip_data[..., 5].long() - 7 * 60) // 5, 0, max_idx)

        raw = torch.cat(
            [
                node_emb[origin_idx], node_emb[dest_idx],
                self.pickup_embed(pickup_tw_early), self.pickup_embed(pickup_tw_late),
                self.dropoff_embed(drop_tw_early), self.dropoff_embed(drop_tw_late),
            ],
            dim=-1,
        )
        return self.project(raw)  # (B, K, D)

    def forward(self, states):
        """states: (B, num_users, 6). Returns (global_state, query_token), each (B, D)."""
        D = self.transformer_embed_dim

        # The current request is the last realized (non-zero) slot.
        is_realized = states.abs().sum(dim=-1) != 0          # (B, num_users)
        current_request_idx = is_realized.sum(dim=1) - 1     # (B,)

        tokens = self._embed_trips(states)                   # (B, num_users, D)
        out = self.transformer(tokens)                       # (B, num_users, D)

        global_state = out.mean(dim=1)                       # (B, D) route context
        idx_gather = current_request_idx.view(-1, 1, 1).expand(-1, 1, D)
        query_token = out.gather(1, idx_gather).squeeze(1)   # (B, D) current request
        return global_state, query_token


# ==============================================================================
#   POLICY / VALUE HEADS
# ==============================================================================

class PolicyNetwork(nn.Module):
    def __init__(
        self,
        travel_time_matrix,
        num_users: int = 30,
        gcn_hidden: int = 32,
        gcn_out: int = 32,
        time_embed_dim: int = 16,
        time_vocab_size: int = 20,
        transformer_embed_dim: int = 64,
        action_dim: int = 16,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 3,
        user_embed_dim: int = 4,
    ):
        super().__init__()
        self.backbone = TripRequestEmbeddingModel(
            travel_time_matrix, num_users=num_users, gcn_hidden=gcn_hidden,
            gcn_out=gcn_out, time_embed_dim=time_embed_dim, time_vocab_size=time_vocab_size,
            transformer_embed_dim=transformer_embed_dim, num_heads=num_heads, num_layers=num_layers,
        )
        # Input = concat(global_state, query_token, user_proba) = 2D + user_embed_dim
        self.network = nn.Sequential(
            nn.Linear(transformer_embed_dim * 2 + user_embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(self, states, user_proba):
        global_state, query_token = self.backbone(states)
        # user_proba (the current request's flexibility distribution) joins ONLY
        # the incoming-request representation, alongside the global context.
        combined = torch.cat([global_state, query_token, user_proba], dim=-1)
        return self.network(combined)  # (B, action_dim) raw logits


class ValueNetwork(nn.Module):
    def __init__(
        self,
        travel_time_matrix,
        num_users: int = 30,
        gcn_hidden: int = 32,
        gcn_out: int = 32,
        time_embed_dim: int = 16,
        time_vocab_size: int = 500,
        transformer_embed_dim: int = 64,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 3,
        user_embed_dim: int = 4,
    ):
        super().__init__()
        self.backbone = TripRequestEmbeddingModel(
            travel_time_matrix, num_users=num_users, gcn_hidden=gcn_hidden,
            gcn_out=gcn_out, time_embed_dim=time_embed_dim, time_vocab_size=time_vocab_size,
            transformer_embed_dim=transformer_embed_dim, num_heads=num_heads, num_layers=num_layers,
        )
        self.network = nn.Sequential(
            nn.Linear(transformer_embed_dim * 2 + user_embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, states, user_proba):
        global_state, query_token = self.backbone(states)
        combined = torch.cat([global_state, query_token, user_proba], dim=-1)
        return self.network(combined)


class ActorCritic(nn.Module):
    def __init__(
        self,
        travel_time_matrix,
        gcn_hidden: int = 32,
        gcn_out: int = 32,
        time_embed_dim: int = 16,
        time_vocab_size=500,
        transformer_embed_dim: int = 64,
        action_dim: int = 16,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 3,
        user_embed_dim: int = 4,
    ):
        super().__init__()
        self.policy_network = PolicyNetwork(
            travel_time_matrix=travel_time_matrix, gcn_hidden=gcn_hidden, gcn_out=gcn_out,
            time_embed_dim=time_embed_dim, time_vocab_size=time_vocab_size,
            transformer_embed_dim=transformer_embed_dim, action_dim=action_dim,
            hidden_dim=hidden_dim, num_heads=num_heads, num_layers=num_layers,
            user_embed_dim=user_embed_dim,
        )
        self.value_network = ValueNetwork(
            travel_time_matrix=travel_time_matrix, gcn_hidden=gcn_hidden, gcn_out=gcn_out,
            time_embed_dim=time_embed_dim, time_vocab_size=time_vocab_size,
            transformer_embed_dim=transformer_embed_dim, hidden_dim=hidden_dim,
            num_heads=num_heads, num_layers=num_layers, user_embed_dim=user_embed_dim,
        )

    def get_logits_and_value(self, state, user_proba):
        logits = self.policy_network(state, user_proba)
        value = self.value_network(state, user_proba)
        return logits, value

    def get_distribution(self, states, user_proba, masks=None):
        logits, values = self.get_logits_and_value(states, user_proba)
        if masks is not None:
            logits = logits.masked_fill(masks == 0, float("-inf"))
        return Categorical(logits=logits), values

    def evaluate(self, states, actions, user_proba, masks=None):
        dist, values = self.get_distribution(states, user_proba, masks)
        return dist.log_prob(actions), values.squeeze(-1), dist.entropy()


class PPOAgent:
    """Proximal Policy Optimization agent with a separate-net MC-value update."""

    def __init__(
        self,
        travel_time_matrix,
        gcn_hidden: int = 32,
        gcn_out: int = 32,
        time_embed_dim: int = 16,
        time_vocab_size=500,
        transformer_embed_dim: int = 64,
        action_dim: int = 16,
        hidden_dim: int = 512,
        num_heads: int = 4,
        num_layers: int = 2,
        user_embed_dim: int = 4,
        value_lr: Dict[str, float] | float | None = None,
        policy_lr: Dict[str, float] | float | None = None,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.1,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 1,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self._autocast_device = self.device.type
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        self.policy = ActorCritic(
            travel_time_matrix=travel_time_matrix, gcn_hidden=gcn_hidden, gcn_out=gcn_out,
            time_embed_dim=time_embed_dim, time_vocab_size=time_vocab_size,
            transformer_embed_dim=transformer_embed_dim, action_dim=action_dim,
            hidden_dim=hidden_dim, num_heads=num_heads, num_layers=num_layers,
            user_embed_dim=user_embed_dim,
        ).to(self.device)

        if isinstance(value_lr, (int, float)) or value_lr is None:
            value_lr = {"backbone": float(value_lr or 1e-4), "network": float(value_lr or 1e-3)}
        if isinstance(policy_lr, (int, float)) or policy_lr is None:
            policy_lr = {"backbone": float(policy_lr or 1e-4), "network": float(policy_lr or 1e-3)}
        self.value_lr = value_lr
        self.policy_lr = policy_lr

        # Optimizers built once so Adam momentum persists across updates.
        self.policy_optimizer = optim.Adam([
            {"params": self.policy.policy_network.backbone.parameters(), "lr": policy_lr["backbone"]},
            {"params": self.policy.policy_network.network.parameters(), "lr": policy_lr["network"]},
        ])
        self.value_optimizer = optim.Adam([
            {"params": self.policy.value_network.backbone.parameters(), "lr": value_lr["backbone"]},
            {"params": self.policy.value_network.network.parameters(), "lr": value_lr["network"]},
        ])

        # Rollout buffer
        self.states: List[torch.Tensor] = []
        self.user_probas: List[torch.Tensor] = []
        self.actions: List[int] = []
        self.log_probs: List[torch.Tensor] = []
        self.rewards: List[float] = []
        self.values: List[torch.Tensor] = []
        self.dones: List[bool] = []
        self.masks: List[Optional[torch.Tensor]] = []

    def select_action_batch(self, states, user_proba, masks=None, epsilon: float = 0.0) -> np.ndarray:
        """
        Sample one action per environment. Masking is applied at the logit level
        (-inf before softmax); epsilon mixes the masked and unmasked policies for
        exploration. Log-probs always come from the distribution actually sampled.
        """
        batch_size = states.shape[0]
        state_tensor = states.to(self.device, dtype=torch.float32)
        # The flexibility distribution is a fixed input feature here; gradients
        # reach the embedding only via its own likelihood loss, never PPO.
        user_proba = user_proba.detach().to(self.device, dtype=torch.float32)
        if masks is not None:
            masks = masks.to(self.device)

        with torch.no_grad():
            with torch.autocast(device_type=self._autocast_device, dtype=torch.bfloat16):
                logits, state_values = self.policy.get_logits_and_value(state_tensor, user_proba)
            logits = logits.float()
            state_values = state_values.float()

            if masks is not None and epsilon < 1.0:
                masked_logits = logits.masked_fill(masks == 0, float("-inf"))
                if epsilon > 0.0:
                    mixed = (1.0 - epsilon) * torch.softmax(masked_logits, dim=-1) \
                        + epsilon * torch.softmax(logits, dim=-1)
                    mixed = torch.clamp(mixed, min=1e-8)
                    dist = Categorical(probs=mixed / mixed.sum(dim=-1, keepdim=True))
                else:
                    dist = Categorical(logits=masked_logits)
            else:
                dist = Categorical(logits=logits)

            actions = dist.sample()
            log_probs = dist.log_prob(actions)

        state_cpu = state_tensor.cpu()
        proba_cpu = user_proba.cpu()
        actions_cpu = actions.cpu()
        log_probs_cpu = log_probs.cpu()
        values_cpu = state_values.squeeze(-1).cpu()
        for i in range(batch_size):
            self.states.append(state_cpu[i])
            self.user_probas.append(proba_cpu[i])
            self.actions.append(actions_cpu[i].item())
            self.log_probs.append(log_probs_cpu[i])
            self.values.append(values_cpu[i])
            self.masks.append(masks[i].cpu() if masks is not None else None)

        return actions.cpu().numpy()

    def store_rewards_batch(self, rewards, dones) -> None:
        for reward, done in zip(rewards, dones):
            self.rewards.append(float(reward))
            self.dones.append(bool(done))

    def update(
        self,
        num_value_epochs: int = 3,
        num_policy_epochs: int = 3,
        batch_size: int = 2048,
        num_envs: Optional[int] = None,
        num_steps: Optional[int] = None,
    ) -> dict:
        """
        1. Monte-Carlo returns (no bootstrap) as value targets.
        2. Fit the value net to those returns.
        3. Recompute TD-0 advantages with the updated value net.
        4. Clipped PPO policy update; stored masks/user-probas are replayed so
           log-probs use the same distribution as during collection.
        """
        if len(self.states) == 0:
            return {}

        states = torch.stack(self.states).to(self.device)
        user_probas = torch.stack(self.user_probas).to(self.device)
        actions = torch.LongTensor(self.actions).to(self.device)
        old_log_probs = torch.stack(self.log_probs).to(self.device)
        rewards = torch.FloatTensor(self.rewards).to(self.device)
        dones = torch.FloatTensor(self.dones).to(self.device)
        num_samples = len(states)

        has_masks = any(m is not None for m in self.masks)
        if has_masks:
            action_dim = self.policy.policy_network.network[-1].out_features
            masks_all = torch.stack([
                m if m is not None else torch.ones(action_dim) for m in self.masks
            ]).to(self.device)
        else:
            masks_all = None

        # STEP 1: MC returns
        if num_envs is not None and num_steps is not None:
            mc_returns = self._compute_mc_returns_parallel(rewards, dones, num_envs, num_steps)
        else:
            mc_returns = self._compute_mc_returns(rewards, dones)

        # Scale rewards/returns to O(1) so the value net fits well under gamma=1.
        # Advantages are renormalized below, so the policy gradient is unaffected.
        return_scale = mc_returns.std().clamp(min=1e-6)
        rewards = rewards / return_scale
        mc_returns = (mc_returns / return_scale).detach()

        # STEP 2: value regression against MC returns
        total_value_loss = 0.0
        num_value_updates = 0
        for _ in range(num_value_epochs):
            idx = np.random.permutation(num_samples)
            for start in range(0, num_samples, batch_size):
                bi = idx[start:start + batch_size]
                with torch.autocast(device_type=self._autocast_device, dtype=torch.bfloat16):
                    predicted_values = self.policy.value_network(states[bi], user_probas[bi])
                value_loss = nn.MSELoss()(predicted_values.squeeze(-1).float(), mc_returns[bi])
                self.value_optimizer.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.policy.value_network.parameters(), self.max_grad_norm)
                self.value_optimizer.step()
                total_value_loss += value_loss.item()
                num_value_updates += 1

        # STEP 3: advantages with the updated value net
        with torch.no_grad():
            val_chunks = []
            for start in range(0, num_samples, batch_size):
                with torch.autocast(device_type=self._autocast_device, dtype=torch.bfloat16):
                    val_chunks.append(
                        self.policy.value_network(
                            states[start:start + batch_size],
                            user_probas[start:start + batch_size],
                        ).squeeze(-1).float()
                    )
            updated_values = torch.cat(val_chunks)

        if num_envs is not None and num_steps is not None:
            advantages, _ = self._compute_gae_parallel(rewards, updated_values, dones, num_envs, num_steps)
        else:
            advantages, _ = self._compute_gae(rewards, updated_values, dones)
        advantages = ((advantages - advantages.mean()) / (advantages.std() + 1e-8)).detach()

        # STEP 4: clipped PPO policy update
        total_policy_loss = total_entropy = total_kl = total_clip_frac = 0.0
        num_policy_updates = 0
        for _ in range(num_policy_epochs):
            idx = np.random.permutation(num_samples)
            for start in range(0, num_samples, batch_size):
                bi = idx[start:start + batch_size]
                batch_masks = masks_all[bi] if masks_all is not None else None
                with torch.autocast(device_type=self._autocast_device, dtype=torch.bfloat16):
                    log_probs_new, _, entropy = self.policy.evaluate(
                        states[bi], actions[bi], user_probas[bi], masks=batch_masks)
                log_probs_new = log_probs_new.float()
                entropy = entropy.float()

                ratio = torch.exp(log_probs_new - old_log_probs[bi])
                with torch.no_grad():
                    total_kl += ((ratio - 1) - (log_probs_new - old_log_probs[bi])).mean().item()
                    total_clip_frac += ((ratio - 1.0).abs() > self.clip_epsilon).float().mean().item()

                surr1 = ratio * advantages[bi]
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages[bi]
                policy_loss = -torch.min(surr1, surr2).mean()
                loss = policy_loss + self.entropy_coef * (-entropy.mean())

                self.policy_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.policy_network.parameters(), self.max_grad_norm)
                self.policy_optimizer.step()

                total_policy_loss += policy_loss.item()
                total_entropy += entropy.mean().item()
                num_policy_updates += 1

        self.clear_buffer()
        return {
            "policy_loss": total_policy_loss / max(num_policy_updates, 1),
            "value_loss": total_value_loss / max(num_value_updates, 1),
            "entropy": total_entropy / max(num_policy_updates, 1),
            "kl_divergence": total_kl / max(num_policy_updates, 1),
            "clipped_frac": total_clip_frac / max(num_policy_updates, 1),
        }

    # ------------------------------------------------------------------
    # Advantage / return estimation
    # ------------------------------------------------------------------

    def _compute_gae(self, rewards, values, dones):
        rewards, values, dones = rewards.flatten(), values.flatten(), dones.flatten()
        advantages = torch.zeros_like(rewards)
        last_advantage = 0.0
        for t in reversed(range(len(rewards))):
            next_value = 0.0 if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            advantages[t] = last_advantage = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_advantage
        return advantages, advantages + values

    def _compute_gae_parallel(self, rewards, values, dones, num_envs, num_steps):
        rewards, values, dones = rewards.flatten(), values.flatten(), dones.flatten()
        # Interleaved layout: [env0_t0, env1_t0, ..., env0_t1, env1_t1, ...]
        rewards_2d = rewards.reshape(num_steps, num_envs).T
        values_2d = values.reshape(num_steps, num_envs).T
        dones_2d = dones.reshape(num_steps, num_envs).T
        advantages_2d = torch.zeros_like(rewards_2d)
        for env_idx in range(num_envs):
            last_advantage = 0.0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1 or dones_2d[env_idx, t]:
                    next_value = 0.0
                else:
                    next_value = values_2d[env_idx, t + 1]
                delta = (rewards_2d[env_idx, t] + self.gamma * next_value * (1 - dones_2d[env_idx, t])
                         - values_2d[env_idx, t])
                advantages_2d[env_idx, t] = last_advantage = (
                    delta + self.gamma * self.gae_lambda * (1 - dones_2d[env_idx, t]) * last_advantage)
        advantages = advantages_2d.T.reshape(-1)
        return advantages, advantages + values

    def _compute_mc_returns(self, rewards, dones):
        rewards, dones = rewards.flatten(), dones.flatten()
        returns = torch.zeros_like(rewards)
        next_return = 0.0
        for t in reversed(range(len(rewards))):
            next_return = rewards[t] + self.gamma * next_return * (1 - dones[t])
            returns[t] = next_return
        return returns

    def _compute_mc_returns_parallel(self, rewards, dones, num_envs, num_steps):
        rewards, dones = rewards.flatten(), dones.flatten()
        rewards_2d = rewards.reshape(num_steps, num_envs).T
        dones_2d = dones.reshape(num_steps, num_envs).T
        returns_2d = torch.zeros_like(rewards_2d)
        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                returns_2d[:, t] = rewards_2d[:, t]
            else:
                returns_2d[:, t] = rewards_2d[:, t] + self.gamma * returns_2d[:, t + 1] * (1 - dones_2d[:, t])
        return returns_2d.T.reshape(-1)

    # ------------------------------------------------------------------
    # Buffer / IO
    # ------------------------------------------------------------------

    def clear_buffer(self) -> None:
        for buf in (self.states, self.user_probas, self.actions, self.log_probs,
                    self.rewards, self.values, self.dones, self.masks):
            buf.clear()

    def save(self, path: str) -> None:
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "value_optimizer": self.value_optimizer.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        if "policy_optimizer" in checkpoint:
            self.policy_optimizer.load_state_dict(checkpoint["policy_optimizer"])
        if "value_optimizer" in checkpoint:
            self.value_optimizer.load_state_dict(checkpoint["value_optimizer"])
