"""
User flexibility embedding.

Each user has a learnable latent vector; an FFN maps it to a distribution over
the 4 flexibility personalities. The distribution is used two ways downstream:
  - argmax/sample -> predicted flexibility -> action mask (request_env lookup)
  - the 4-dim probability vector itself is fed into the PPO state (ppo_scheduler)

`likelihood_loss` trains the embedding from online (user, action, accepted)
observations, where `OnlineTravelerDataset` turns each observation into an
indicator over which personalities are consistent with what was observed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

# Order matters: index <-> personality must match request_env / train.py
flexibility_personalities = [
    "flexible for late dropoff, but inflexible for early pickup",
    "flexible for early pickup, but inflexible for late dropoff",
    "inflexible for any schedule changes",
    "flexible for both early pickup and late dropoff",
]


class EmbeddingFFN(nn.Module):
    def __init__(self, num_entities, embed_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_entities, embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
            nn.Softmax(dim=-1),
        )  # output_dim = number of flexibility personalities

    def get_embed(self):
        return self.embedding.weight

    def forward(self, entity_ids):
        return self.ffn(self.embedding(entity_ids))


class OnlineTravelerDataset(Dataset):
    """
    Turns online (traveler_id, action, accepted) rows into per-personality
    indicator targets. For each observation, look up in the augmented CSV what
    every personality would decide for the chosen action; the indicator is 1 for
    a personality iff it would have made the same accept/reject as observed.
    """

    def __init__(self, df_online, flexibility_personalities, action_space_map, csv_path=None):
        df_online = df_online.copy()
        if csv_path is None:
            csv_path = Path(__file__).parent / "traveler_decisions_augmented.csv"

        # O(1) lookup: (id, purpose, dep, arr, dep_tw, arr_tw, |p_shift|, |d_shift|) -> {personality: decision}
        csv_df = pd.read_csv(csv_path)
        self.lookup_cache = {}
        for _, row in csv_df.iterrows():
            key = (
                int(row["traveler_id"]),
                str(row["trip_purpose"]),
                str(row["departure_location"]),
                str(row["arrival_location"]),
                str(row["departure_time_window"]),
                str(row["arrival_time_window"]),
                int(row["pickup_shift_min"]),
                int(row["dropoff_shift_min"]),
            )
            self.lookup_cache[key] = {f: row[f] for f in flexibility_personalities}

        # traveler_id in the buffer is 1-indexed; embedding layer wants 0-indexed
        if df_online["traveler_id"].min() >= 1:
            df_online["traveler_id"] = df_online["traveler_id"] - 1

        self.num_samples = df_online.shape[0]
        self.entity_ids = torch.from_numpy(np.array(df_online["traveler_id"])).long()
        self.decisions = torch.from_numpy(np.array(df_online["accepted"].astype(int)))

        actions = df_online["action"].values
        accepted = df_online["accepted"].values
        n_flex = len(flexibility_personalities)
        self.ind_matrix = torch.zeros((self.num_samples, n_flex), dtype=torch.float32)
        self.decision_matrix = torch.zeros((self.num_samples, n_flex), dtype=torch.float32)

        for i in range(self.num_samples):
            sample = df_online.iloc[i]
            for l in range(n_flex):
                would_accept = self._would_accept(sample, l, actions[i], action_space_map, flexibility_personalities)
                self.decision_matrix[i, l] = float(would_accept)
                self.ind_matrix[i, l] = float(would_accept == accepted[i])

    def _would_accept(self, sample, flex_idx, action_idx, action_space_map, flexibility_personalities):
        pickup_shift, dropoff_shift = action_space_map[action_idx]
        key = (
            int(sample["traveler_id"]) + 1,
            str(sample["trip_purpose"]),
            str(sample["departure_location"]),
            str(sample["arrival_location"]),
            str(sample["departure_time_window"]),
            str(sample["arrival_time_window"]),
            abs(int(pickup_shift)),
            abs(int(dropoff_shift)),
        )
        decisions = self.lookup_cache.get(key)
        if decisions is None:
            return False
        return decisions[flexibility_personalities[flex_idx]] == "accept"

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.entity_ids[idx], self.decisions[idx], self.ind_matrix[idx, :], self.decision_matrix[idx, :]


def likelihood_loss(
    beta_matrix: torch.Tensor,
    P_z_given_d: torch.Tensor,
    ind_matrix: torch.Tensor,
    alpha_e: float = 0.5,
    alpha: float = 0.4,
    eps: float = 1e-9,
    unbiased_var: bool = False,
) -> torch.Tensor:
    """
    Loss = - sum_i sum_l w_tilde[i,l] * log P(z_l | d_i)
           + alpha * sum_m ( var(beta[:,m]) / mean_var - 1 )^2

    w_tilde reweights each personality by how plausibly it explains observation i
    (its predicted prob among the consistent personalities), with an `alpha_e`
    discount when every personality agrees. The beta variance term spreads the
    latent dimensions so the embedding does not collapse.
    """
    P_z_given_d = P_z_given_d.clamp(min=1e-4, max=1.0 - 1e-4)
    P_z_given_d = P_z_given_d / P_z_given_d.sum(dim=1, keepdim=True)

    numerator = P_z_given_d * ind_matrix
    denominator = torch.sum(numerator, dim=1, keepdim=True).clamp(min=eps)
    w_normalized = numerator / denominator

    ind_prod = torch.prod(ind_matrix, dim=1, keepdim=True)
    adjustment = (1 - alpha_e * ind_prod).clamp(min=0.0)
    w_tilde = w_normalized * adjustment

    logP = torch.log(P_z_given_d.clamp(min=eps))
    weighted_loglik = torch.sum(w_tilde * logP)

    var_dims = beta_matrix.var(dim=0, unbiased=unbiased_var)
    mean_var = var_dims.mean()
    if mean_var.item() == 0.0:
        reg_term = torch.tensor(0.0, device=beta_matrix.device, dtype=beta_matrix.dtype)
    else:
        ratio = var_dims / (mean_var + 1e-12)
        reg_term = torch.sum((ratio - 1.0) ** 2)

    return -(weighted_loglik + alpha * reg_term)
