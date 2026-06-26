"""
Dynamic Vehicle Routing Problem with Time Windows (DVRP-TW) environment.

A dispatcher receives trip requests one at a time and negotiates a time-window
shift before routing. The agent picks one of 16 shift combinations
(pickup earlier x dropoff later); the traveler accepts/rejects from precomputed
flexibility decisions; routing cost is scored by a neural DARP solver.

State (per step): tensor (batch, num_customers, 6) of [origin_h3, pickup_tw_early,
pickup_tw_late, dest_h3, dropoff_tw_early, dropoff_tw_late]. Slots 0..i are the
realized requests so far; slot i is the incoming request; later slots are zero.

Action: int in [0, 15] -> (pickup_shift, dropoff_shift) from ACTION_MAP.
Reward: previous_cost - new_cost  (telescoping; sum over an episode = -route cost).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple, Union

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
from tensordict.tensordict import TensorDict

from oracle_env import PDPTWEnv
from oracle_generator import SFGenerator
from oracle_policy import PDPTWAttentionPolicy
from or_tools import darp_solver

# Node-indexed TensorDict fields that get sliced / concatenated together
NODE_FIELDS = {
    "h3_indices", "time_windows", "demand", "locs",
    "action_mask", "visited", "completed", "user_id",
}

ACTION_MAP = [
    (-30, 0), (-30, 10), (-30, 20), (-30, 30),
    (-20, 0), (-20, 10), (-20, 20), (-20, 30),
    (-10, 0), (-10, 10), (-10, 20), (-10, 30),
    (  0, 0), (  0, 10), (  0, 20), (  0, 30),
]

# Index <-> personality order; must match user_embedding / train.py
FLEX_ORDER_FOR_MASKS = [
    "flexible for late dropoff, but inflexible for early pickup",
    "flexible for early pickup, but inflexible for late dropoff",
    "inflexible for any schedule changes",
    "flexible for both early pickup and late dropoff",
]


def _slice_nodes(td: TensorDict, indices: list[int]) -> TensorDict:
    out = td.clone()
    for key in NODE_FIELDS:
        if key in td.keys():
            out[key] = td[key][:, indices]
    return out


def _concat_nodes(base: TensorDict, addition: TensorDict) -> TensorDict:
    out = base.clone()
    for key in NODE_FIELDS:
        if key in base.keys() and key in addition.keys():
            out[key] = torch.cat([base[key], addition[key]], dim=1)
    return out


def _reset_dynamic_fields(td: TensorDict) -> TensorDict:
    """Zero out mutable routing state so the solver starts fresh."""
    out = td.clone()
    for key in ("visited", "completed", "used_capacity", "current_node",
                "i", "pending_schedule", "pending_count"):
        if key in out.keys():
            out[key] = torch.zeros_like(out[key])
    return out


def _unwrap_metadata(trip_md, batch_idx: int):
    """Extract the per-traveler metadata dict for one batch element."""
    if trip_md is None:
        return None
    md = trip_md
    if not isinstance(md, dict) and hasattr(md, "__len__"):
        md = md[batch_idx] if batch_idx < len(md) else {}
    if hasattr(md, "data"):
        md = md.data
    return md if isinstance(md, dict) else None


class DVRPEnv:
    """Batched Dynamic Vehicle Routing with Time Windows environment."""

    def __init__(
        self,
        num_customers: int = 30,
        max_vehicles: int = 5,
        solver_time_limit: int = 1,
        acceptance_rate: float = 0,
        seed: Optional[int] = None,
        patience_factor: float = 0,
        batch_size: int = 1,
        model_path: Optional[str] = None,
        traveler_decisions_path: Optional[str] = None,
        device: str = "cuda",
    ):
        self.num_customers = num_customers
        self.max_vehicles = max_vehicles
        self.solver_time_limit = solver_time_limit
        self.acceptance_rate = acceptance_rate
        self.patience_factor = patience_factor
        self.batch_size = int(batch_size)
        self.device = device
        self.action_tensor = torch.tensor(ACTION_MAP, device=device)

        # Instance generator + DARP env wrapper
        csv_path = Path(__file__).with_name("traveler_trip_types_res_7.csv")
        ttm_path = Path(__file__).with_name("travel_time_matrix_res_7.csv")
        generator = SFGenerator(
            csv_path=csv_path, travel_time_matrix_path=ttm_path,
            num_customers=num_customers, seed=seed,
        )
        self.data_generator = PDPTWEnv(generator=generator)
        self.num_distinct_locations = generator.travel_time_matrix.shape[0]

        # Episode state (set in reset())
        self.pending_requests: Optional[TensorDict] = None
        self.current_requests: Optional[TensorDict] = None
        self.current_step = 0
        self.previous_cost = torch.zeros(self.batch_size, device=device)

        # Neural routing policy (used as the cost oracle when provided)
        self.policy = None
        if model_path is not None and Path(model_path).exists():
            torch.serialization.add_safe_globals([PDPTWEnv])
            ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
            state = ckpt.get("policy_state_dict", ckpt.get("state_dict", ckpt))
            model = PDPTWAttentionPolicy()
            model.load_state_dict(state, strict=False)
            self.policy = model.to(device).eval()
        elif model_path is not None:
            print(f"Warning: model_path not found ({model_path}); running without policy.")

        # Accept/reject lookup:
        #   (id, purpose, dep, arr, |p_shift|, |d_shift|)
        #     -> [observed_decision, [decision_for_each_personality]]
        if traveler_decisions_path is None:
            traveler_decisions_path = str(Path(__file__).with_name("traveler_decisions_augmented.csv"))
        df = pd.read_csv(traveler_decisions_path)
        self.decision_lookup = {}
        for _, row in df.iterrows():
            key = (int(row["traveler_id"]), row["trip_purpose"].strip(),
                   row["departure_location"].strip(), row["arrival_location"].strip(),
                   int(row["pickup_shift_min"]), int(row["dropoff_shift_min"]))
            self.decision_lookup[key] = [
                row[row["flexibility"]].strip() == "accept",
                [row[flex] == "accept" for flex in FLEX_ORDER_FOR_MASKS],
            ]

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> Tuple[torch.Tensor, dict]:
        if seed is not None:
            np.random.seed(seed)
        self.pending_requests = self.data_generator.reset(batch_size=[self.batch_size]).to(self.device)
        self.current_requests = _slice_nodes(self.pending_requests, [0])  # depot only
        self.current_step = 0
        self.previous_cost = torch.zeros(self.batch_size, device=self.device)
        return self._get_observation(), {"total_requests": self.num_customers, "current_cost": self.previous_cost}

    def step(self, action: Union[int, torch.Tensor, np.ndarray]):
        if not isinstance(action, torch.Tensor):
            action = torch.tensor(action, device=self.device, dtype=torch.long)
        if action.dim() == 0:
            action = action.unsqueeze(0).expand(self.batch_size)

        pd_idx = [2 * self.current_step + 1, 2 * self.current_step + 2]
        new_request = _slice_nodes(self.pending_requests, pd_idx)
        shifts = self.action_tensor[action]                 # [B, 2]
        pickup_shifts, dropoff_shifts = shifts[:, 0], shifts[:, 1]

        accepted = self._get_accepted(pickup_shifts, dropoff_shifts)
        # Rejected requests keep their original window (zero shift).
        final_p = pickup_shifts * accepted.float()
        final_d = dropoff_shifts * accepted.float()

        perturbed = new_request.clone()
        tw = perturbed["time_windows"].clone()
        tw[:, 0, :] += final_p.view(-1, 1)
        tw[:, 1, :] += final_d.view(-1, 1)
        perturbed["time_windows"] = tw.clamp(min=0)

        self.current_requests = _concat_nodes(self.current_requests, perturbed)
        new_costs = self._evaluate_costs(_reset_dynamic_fields(self.current_requests))

        rewards = self.previous_cost - new_costs
        self.previous_cost = new_costs
        self.current_step += 1
        done = self.current_step >= self.num_customers
        state = None if done else self._get_observation()
        return (
            state,
            rewards,
            accepted.float(),
            torch.full((self.batch_size,), done, dtype=torch.bool, device=self.device),
            {"step": self.current_step, "current_cost": new_costs, "accepted": accepted},
        )

    # ------------------------------------------------------------------
    # Acceptance / cost
    # ------------------------------------------------------------------

    def _get_accepted(self, pickup_shifts, dropoff_shifts) -> torch.Tensor:
        accepted = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        pickup_idx = 2 * self.current_step + 1
        user_ids = self.pending_requests["user_id"][:, pickup_idx]
        trip_md = self.pending_requests["trip_metadata"]
        for b in range(self.batch_size):
            uid = int(user_ids[b].item())
            user_meta = _unwrap_metadata(trip_md, b).get(uid)
            key = (uid, user_meta["trip_purpose"].strip(),
                   user_meta["departure_location"].strip(),
                   user_meta["arrival_location"].strip(),
                   abs(int(pickup_shifts[b].item())),
                   abs(int(dropoff_shifts[b].item())))
            accepted[b] = self.decision_lookup[key][0]
        return accepted

    def _evaluate_costs(self, solver_td: TensorDict) -> torch.Tensor:
        if self.policy is not None:
            with torch.no_grad():
                out = self.policy(solver_td.to(self.device), env=self.data_generator,
                                  phase="test", decode_type="greedy", return_actions=True)
            return -out["reward"]  # policy reward is negative route cost

        costs = torch.zeros(self.batch_size, device=self.device)
        for b in range(self.batch_size):
            result = darp_solver(solver_td[b:b + 1], max_vehicles=self.max_vehicles,
                                 time_limit_seconds=self.solver_time_limit)
            costs[b] = float(result["total_time"])
        return costs

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_observation(self) -> torch.Tensor:
        B, N, s = self.batch_size, self.num_customers, self.current_step
        state = torch.zeros((B, N, 6), device=self.device)

        # Slots 0..s-1: realized (already perturbed) requests
        if s > 0:
            p_idx = torch.arange(1, 2 * s + 1, 2, device=self.device)
            d_idx = torch.arange(2, 2 * s + 2, 2, device=self.device)
            state[:, :s, 0] = self.current_requests["h3_indices"][:, p_idx]
            state[:, :s, 1] = self.current_requests["time_windows"][:, p_idx, 0]
            state[:, :s, 2] = self.current_requests["time_windows"][:, p_idx, 1]
            state[:, :s, 3] = self.current_requests["h3_indices"][:, d_idx]
            state[:, :s, 4] = self.current_requests["time_windows"][:, d_idx, 0]
            state[:, :s, 5] = self.current_requests["time_windows"][:, d_idx, 1]

        # Slot s: the incoming (unperturbed) request
        req = _slice_nodes(self.pending_requests, [2 * s + 1, 2 * s + 2])
        state[:, s, 0] = req["h3_indices"][:, 0]
        state[:, s, 1] = req["time_windows"][:, 0, 0]
        state[:, s, 2] = req["time_windows"][:, 0, 1]
        state[:, s, 3] = req["h3_indices"][:, 1]
        state[:, s, 4] = req["time_windows"][:, 1, 0]
        state[:, s, 5] = req["time_windows"][:, 1, 1]
        return state
