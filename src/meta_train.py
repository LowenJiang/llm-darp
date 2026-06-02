"""
Main training script for DVRP-TW with PPO (Batched Version)

This script trains a PPO agent to optimize time window perturbations in a 
Dynamic Vehicle Routing Problem. It utilizes a batched environment to 
collect experience in parallel.

Updates:
- Corrected Epsilon-Greedy logic: Randomizes flexibility personality instead of ignoring masks.
"""
#. python src/meta_train.py --episodes 100_000 --num-envs 512 --ckpt-dir ./checkpoints/Feb_01_1 --log-dir ./runs/Feb_01_1 --solver-ckpt ./checkpoints/Jan_2501/best.pt

from __future__ import annotations
import importlib
import argparse
import os
import math
from collections import deque
from pathlib import Path
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tensordict import TensorDict
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

# Import specific modules
from dvrp_env import DVRPEnv
from dvrp_agent import PPOAgent
from dvrp_embedding import EmbeddingFFN, OnlineTravelerDataset, likelihood_loss

# Action space mapping for mask computation: (pickup_shift, dropoff_shift)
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


def prepare_agent_observation(obs: TensorDict, as_numpy: bool = False) -> torch.Tensor | np.ndarray:
    """
    PREPARE the state for PPO agent: 
    transforming the obs state from the dvrpenv to the ppo state
    This part can be flexible to adapt to different ppoagent.
    This is correct. Feedable to GNN agent. Checked
    """
    # Concatenate history and new request along the sequence dimension
    full_state = torch.cat([obs['fixed'], obs['new']], dim=1)
    if as_numpy:
        return full_state.cpu().numpy()
    return full_state

def get_masks(
    env: DVRPEnv, # batched
    user_ids: np.ndarray, # 1d array of users at "this step"
    target_flexibilities: torch.Tensor, # [batch_size, num_users] or [batch_size],
    decisions, 
    device: str
) -> torch.Tensor:
    """
    Compute action masks for the batched environment based on traveler constraints
    and the PREDICTED FLEXIBILITY
    This mask is looked up from the augmented csv. # we take this to be from LLM: guessing a mask
    Information to lookup: traveler_id, flexibility, trip_purpose, departure_location, arrival_location -> Mask over 16 actions
    """
    batch_size = target_flexibilities.shape[0]  # Should be number of environments (300)
    
    num_actions = 16
    
    # Default: Allow all actions (1s)

    masks = torch.ones((batch_size, num_actions), dtype=torch.float32, device=device)
    
    flexibility_columns = FLEXIBILITY_PERSONALITIES

    # For each environment in the batch
    for env_i in range(batch_size):
        u_id = user_ids[env_i] if len(user_ids) == batch_size else user_ids[0]  # Handle if same user across all envs
        #print(u_id)
        # Get metadata for this specific user in this specific environment
        user_meta = env.pending_requests['trip_metadata'][env_i][u_id]

        # Get predicted flexibility for this environment
        
        flex_idx = target_flexibilities[env_i].item()

        flex_col = flexibility_columns[flex_idx]
        #print(flex_col)
        # Build mask for all 16 actions for this environment
        decisions = env.decision_lookup
        action_mask = []

        base_key = (
            int(u_id),
            str(user_meta["trip_purpose"]).strip(),
            str(user_meta["departure_location"]).strip(),
            str(user_meta["arrival_location"]).strip(),
        )
        for pickup_shift, dropoff_shift in ACTION_SPACE_MAP:
            pickup_shift_min = abs(pickup_shift)
            dropoff_shift_min = abs(dropoff_shift)
            key = base_key + (int(pickup_shift_min), int(dropoff_shift_min))
            # the dict has keys of a tuple; the lookup returns an 
            # [actual-response, [hypo-response-if-given-personalities]]
            
            user_decisions_per_type = decisions.get(key)[1]
            
            if user_decisions_per_type is None:
                print("Not found decision error")
                # Presumbaly, it is always found 
            decision = user_decisions_per_type[flex_idx]
            action_mask.append(1.0 if decision else 0.0)

        #print(action_mask)
        masks[env_i] = torch.tensor(action_mask, device=device, dtype=torch.float32)

    masks[:, 12] = 1.0
    return masks  # [batch_size, 16]

def train(
    num_episodes: int,
    num_customers: int,
    num_envs: int,
    ckpt_dir: str,
    log_dir: str,
    save_interval: int,
    log_interval: int,
    device: str,
    seed: int,
    resume_path: str,
    solver_ckpt: str | None,
):
    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    
    decisions_path = Path(__file__).with_name("traveler_decisions_augmented.csv")
    traveler_decisions_path = str(decisions_path)
    model_path = solver_ckpt

    num_epochs = max(1, num_episodes // num_envs) # epochs
    print("="*50)
    print(f"Initializing {num_envs} parallel environments (Batched execution)...")
    print("="*50)

    env = DVRPEnv(
        num_customers=num_customers,
        batch_size=num_envs,
        device=device,
        traveler_decisions_path=traveler_decisions_path,
        model_path=model_path
    )

    # baseline_env = copy.deepcopy(env) # No need for baseline env! 

    # 2. Initialize Agent
    tt_matrix = env.data_generator.generator.travel_time_matrix.to(device) # 31*31
    traveler_decisions = pd.read_csv(traveler_decisions_path)
    
    #tt_matrix = 1/(tt_matrix+ torch.eye(tt_matrix.shape[0]))
    sigma = tt_matrix[tt_matrix>0].median()
    tt_matrix = torch.exp(-tt_matrix**2 / sigma**2)
    #tt_matrix = tt_a.fill_diagonal_(0)

    print(tt_matrix)
    #print(f"{1/tt_matrix+ np.eye(tt_matrix[0])*2 }")
    agent = PPOAgent(
        travel_time_matrix=tt_matrix,
        gcn_hidden=128,
        gcn_out=32,
        time_embed_dim=8,
        time_vocab_size=125, # 7-17；10 h -> 10 min interval - 60 #! 1500-> 20 , matching the 20 time slots for state space
        transformer_embed_dim=128,
        action_dim=16,
        hidden_dim=512,
        policy_lr=5e-5,
        value_lr=3e-4,
        gamma=1,
        gae_lambda=0.95,
        device=device,
        entropy_coef=0,
        clip_epsilon=0.2
    )


    if resume_path:
        print(f"Loading checkpoint {resume_path}...")
        agent.load(resume_path)

    # 3. Initialize Embedding Model
    print("="*50)
    print("Initialize Embedding Model")
    print("="*50)
    embedding_model = EmbeddingFFN(
        num_entities=30,
        embed_dim=64,
        hidden_dim=128,
        output_dim=4
    ).to(device)
    embedding_model.eval()

    online_data = deque(maxlen=3000000) # 500*30*20 = 300000 

    
    # Initialize TensorBoard
    writer = SummaryWriter(log_dir=str(log_path))
    writer.add_text("run/config", f"num_envs={num_envs}, episodes={num_episodes}, device={device}")

    total_steps = 0
    embedding_update_epoch = 5 #! Disabled embedding update for now

    print("Starting training loop...")

    # --- Training Loop ---
    for epoch in range(1, num_epochs + 1):
        # Calculate the pre-perturbation cost
        
        obs, info = env.reset()
        baseline = copy.deepcopy(env)
        baseline_cost = np.array(baseline._evaluate_costs(baseline.pending_requests))
        #epoch_improvement = torch.zeros(num_envs, device=device)
        #epoch_accepted = torch.zeros(num_envs, device=device) # Each epoch run 128 parallel envs

        rl_reward = []
        acceptance = []
        action_epsilon = 0 #initial_epsilon - (initial_epsilon - final_epsilon) * (epoch - 1) / max(num_epochs - 1, 1)
        
        if epoch <= embedding_update_epoch:
            epsilon = 0
            action_epsilon = 1 # mask has no weights
        else:
            action_epsilon = 0.0

        #base_info = None

        with tqdm(range(num_customers), desc=f"Epoch {epoch}/{num_epochs}", unit="step") as pbar:
            for step in pbar: # 30 steps in total; user_id is 1,2,...30
                user_ids_np = np.full(num_envs, step + 1)
                with torch.no_grad():
                    u_embed_ids = torch.full((num_envs,), step, dtype=torch.long, device=device) #contains: 1 1 1 1 ...
                    pred_proba = embedding_model(u_embed_ids) # start from 0? 

                    dist = torch.distributions.Categorical(probs=pred_proba)
                    target_flexs = dist.sample() 

                    # Overwrite with Real flexes
                    """
                    TODO: Let us try to override the target flexes prediction and use real known flexibility as an ablation
                     in traveler_trip_type_res_7.csv, query column traveler_id = user_id and column[flexibility] being the 
                     actual flexibility type of the user (in flexibility_personalities but not numeric)
                     To make minimal change, query the real personality, and return to the numeric index kept in accordance with existing code 
                     output target_flex so it overwrites
                    """
                    
                    # Overwrite with Real flexes
                    # Build a mapping from flexibility string to index
                    flex_to_idx = {f: i for i, f in enumerate(FLEXIBILITY_PERSONALITIES)}
                    
                    # Query real flexibility from the traveler decisions CSV
                    real_flexs = torch.zeros(num_envs, dtype=torch.long, device=device)
                    for b in range(num_envs):
                        uid = int(user_ids_np[b])
                        rows = traveler_decisions.loc[traveler_decisions['traveler_id'] == uid, 'flexibility']
                        if len(rows) > 0:
                            flex_str = str(rows.iloc[0]).strip()
                            real_flexs[b] = flex_to_idx.get(flex_str, 0)
                            #print(f"{flex_str=}")
                        else:

                            print("Real Flex Not found")


                    #target_flexs = real_flexs

                

                    #random_flexs = torch.randint(0, 4, (num_envs,), device=device)

                    #rand_vals = torch.rand(num_envs, device=device) # with (starting epsilon) probability set random category
                    #explore_mask = (rand_vals < epsilon)

                    # apply the explore_mask as a filter for random / prediction
                    #target_flexs = torch.where(explore_mask, random_flexs, predicted_flexs) #Now its all target flexes

                # predicted mask 
                #! This line need to check

                masks = get_masks(env, user_ids_np, target_flexs, decisions=traveler_decisions, device='cpu') # [batch_size, 16(actions)]

                # returning (num_cus, num_env)

                #current_state = prepare_agent_observation(obs)
                #action_np = agent.select_action_batch(current_state, masks=masks, epsilon=action_epsilon) #action_epsilon: applied on the logits
                #print(obs)

                
                if action_epsilon > 0:
                    action = agent.select_action_batch(obs, masks=None, epsilon=action_epsilon)
                else:
                    action = agent.select_action_batch(obs, masks=masks, epsilon=action_epsilon)
                
                #action = agent.select_action_batch(obs, masks=masks)
                # print mask
                #action_tensor = torch.tensor(action_np, device=device, dtype=torch.long)
                #next_obs, env_reward, term, trunc, info = env.step(action_tensor) #! Here the reward is taken as step diff, telescopable
                obs, reward, accepted, done, info = env.step(action)

                rl_reward.append(reward)
                acceptance.append(accepted)

                
                #epoch_accepted += info['accepted'].float() # this needs to be checked : The acceptance rate is not normal. What is the accepted format?
                #print accepted
                #is_last_step = (step == num_customers - 1) 
                #dones = (term | trunc).cpu().numpy()
                #if is_last_step:
                 #   dones[:] = True 

                #! adjusted reward must be changed
                agent.store_rewards_batch(rewards=reward, dones=done)

                #accepted_np = info['accepted'].cpu().numpy()

                for b in range(num_envs):
                    trip_metadata_list = env.pending_requests.get("trip_metadata", None)
                    user_meta = None
                    if trip_metadata_list is not None:
                        md = trip_metadata_list
                        if not isinstance(md, dict) and hasattr(md, "__len__"):
                            md = md[b] if b < len(md) else {}
                        if hasattr(md, "data"):
                            md = md.data
                        if isinstance(md, dict):
                            user_meta = md.get(int(user_ids_np[b]))

                    online_data.append({
                        'traveler_id': int(user_ids_np[b]),
                        'action': int(action[b]),
                        'accepted': int(accepted[b]),
                        'trip_purpose': user_meta.get("trip_purpose") if user_meta else None,
                        'departure_location': user_meta.get("departure_location") if user_meta else None,
                        'arrival_location': user_meta.get("arrival_location") if user_meta else None,
                        'departure_time_window': user_meta.get("departure_time_window") if user_meta else None,
                        'arrival_time_window': user_meta.get("arrival_time_window") if user_meta else None,
                    })

                #obs = next_obs
                total_steps += num_envs

                # ?
                """                  
                curr_acc = (epoch_accepted.mean().item() / (step + 1))
                curr_cum_rew = epoch_improvement.mean().item()
                best_improve = epoch_improvement.max().item()
                pbar.set_postfix({
                    "CumRew": f"{curr_cum_rew:.1f}", 
                    "BestImp": f"{best_improve:.1f}",
                    "Acc": f"{curr_acc:.1%}",
                    "Eps": f"{epsilon:.2f}"
                })"""

        # --- End of Epoch: Updates ---
        # Write: acceptance rate, improvement rate, average baseline cost, average perturbed cost
        final_cost = np.array(rl_reward).sum(axis=0)


        avg_route = final_cost.sum()/num_envs
        imp_all = (final_cost + baseline_cost)/baseline_cost 
        imp = np.mean((final_cost + baseline_cost)/baseline_cost )
        acc = np.mean(np.array(acceptance).sum(axis=0)/num_customers)
        print(f"{imp=}")
        print(f"{acc=}")
        print(f"{avg_route=}")
        writer.add_scalar("stats/avg_route", avg_route, epoch)
        writer.add_scalar("stats/improvement", imp*100, epoch)
        writer.add_scalar("stats/acceptance", acc*100, epoch)
        writer.add_scalar("stats/largest_imp", np.max(imp_all)*100, epoch)
        writer.add_scalar("stats/smallest_imp", np.min(imp_all)*100, epoch)

        #print(f"{final_cost=}")

        stats = agent.update(
            num_value_epochs=5,
            num_policy_epochs=3,
            batch_size=128,
            num_envs=num_envs,
            num_steps=num_customers
        )
        if stats:
            writer.add_scalar("loss/policy", stats.get("policy_loss", 0.0), epoch)
            writer.add_scalar("loss/value", stats.get("value_loss", 0.0), epoch)
            writer.add_scalar("loss/entropy", stats.get("entropy", 0.0), epoch)
            writer.add_scalar("stats/kl_divergence", stats.get("kl_divergence", 0.0), epoch)
            writer.add_scalar("stats/clipped_frac", stats.get("clipped_frac", 0.0), epoch)


        # this part is embedding update logic
        if len(online_data) > 0 and epoch % embedding_update_epoch == 0:

            print(f"\n[Embedding] Updating model with {len(online_data)} samples...")
            df_online = pd.DataFrame(list(online_data))
            df_online = df_online.sample(frac=1).reset_index(drop=True)
            required_cols = [
                "traveler_id",
                "action",
                "accepted"
                #"trip_purpose",
                #"departure_location",
                #"arrival_location",
                #"departure_time_window",
                #"arrival_time_window",
            ]
            print("online dataframe:")
            print(df_online)
            df_online = df_online.dropna(subset=required_cols)
            if len(df_online) < 10:
                print("  [Embedding] Skipping update (insufficient rows with full metadata).")
            else:
                split_idx = int(0.9 * len(df_online))
                df_train = df_online.iloc[:split_idx]
                df_eval = df_online.iloc[split_idx:]

                dataset_train = OnlineTravelerDataset(
                    df_train,
                    FLEXIBILITY_PERSONALITIES,
                    ACTION_SPACE_MAP,
                )
                dataset_eval = OnlineTravelerDataset(
                    df_eval,
                    FLEXIBILITY_PERSONALITIES,
                    ACTION_SPACE_MAP,
                )

                optimizer = optim.Adam(embedding_model.parameters(), lr=1e-3)

                sub_epochs = 30
                batch_size = 128

                dataloader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)
                dataloader_eval = DataLoader(dataset_eval, batch_size=batch_size, shuffle=False)

                for sub_epoch in range(sub_epochs):
                    embedding_model.train()
                    total_loss = 0.0
                    for entity_ids, _, ind_matrix, _ in dataloader_train:
                        entity_ids = entity_ids.to(device)
                        ind_matrix = ind_matrix.to(device)
                        optimizer.zero_grad()
                        pred_proba = embedding_model(entity_ids)
                        beta_matrix = embedding_model.get_embed()
                        loss = likelihood_loss(beta_matrix, pred_proba, ind_matrix, alpha_e=0.5, alpha=0.4, eps=1e-9, unbiased_var=False)
                        loss.backward()
                        optimizer.step()
                        total_loss += loss.item() * len(entity_ids)

                    if sub_epoch % 10 == 0:
                        avg_loss_train = total_loss / len(dataset_train)
                        embedding_model.eval()
                        eval_loss = 0.0
                        for entity_ids, _, ind_matrix, _ in dataloader_eval:
                            entity_ids = entity_ids.to(device)
                            ind_matrix = ind_matrix.to(device)
                            with torch.no_grad():
                                pred_proba = embedding_model(entity_ids)
                                beta_matrix = embedding_model.get_embed()
                                loss = likelihood_loss(beta_matrix, pred_proba, ind_matrix, alpha_e=0.5, alpha=0.4, eps=1e-9, unbiased_var=False)
                                eval_loss += loss.item() * len(entity_ids)
                        avg_loss_eval = eval_loss / len(dataset_eval)
                        print(f"  SubEpoch {sub_epoch}: Train Loss={avg_loss_train:.4f}, Eval Loss={avg_loss_eval:.4f}")

                embedding_model.eval()
        
        if epoch % save_interval == 0:
            agent.save(str(ckpt_path / f"policy_ep{epoch}.pt"))
            

    print("Training Complete.")
    agent.save(str(ckpt_path / "policy_final.pt"))
    writer.close()


def test_online_dataset(
    num_envs: int = 32,
    num_customers: int = 30,
    device: str = "cpu",
    seed: int = 42,
    solver_ckpt ="checkpoints/Feb_01_6_finetune/latest.pt",
) -> None:
    """
    Only for Testing
    Docstring for test_online_dataset
    
    :param num_envs: Description
    :type num_envs: int
    :param num_customers: Description
    :type num_customers: int
    :param device: Description
    :type device: str
    :param seed: Description
    :type seed: int
    :param solver_ckpt: Description
    """
    if solver_ckpt is None:
        raise ValueError("solver_ckpt is required to use the saved neural solver.")
    env = DVRPEnv(
        num_customers=num_customers,
        batch_size=num_envs,
        seed=seed,
        device=device,
        model_path=solver_ckpt,
    )

    tt_matrix = env.data_generator.generator.travel_time_matrix.to(device)
    agent = PPOAgent(
        travel_time_matrix=1/tt_matrix,
        gcn_hidden=32,
        gcn_out=32,
        time_embed_dim=16,
        time_vocab_size=1500,
        transformer_embed_dim=64,
        action_dim=16,
        hidden_dim=512,
        policy_lr=1e-4,
        value_lr=3e-4,
        device=device,
        entropy_coef=0.01
    )

    embedding_model = EmbeddingFFN(
        num_entities=30,
        embed_dim=64,
        hidden_dim=128,
        output_dim=4,
    ).to(device)
    embedding_model.eval()

    online_data = deque(maxlen=512000)

    obs, _ = env.reset()
    epsilon = 0.2

    for step in range(num_customers):
        action_epsilon = 0.0
        user_ids_np = np.full(num_envs, step + 1)
        with torch.no_grad():
            u_embed_ids = torch.full((num_envs,), step, dtype=torch.long, device=device)
            pred_proba = embedding_model(u_embed_ids)
            dist = torch.distributions.Categorical(probs=pred_proba)
            predicted_flexs = dist.sample()

            random_flexs = torch.randint(0, 4, (num_envs,), device=device)
            rand_vals = torch.rand(num_envs, device=device)
            explore_mask = rand_vals < epsilon
            target_flexs = torch.where(explore_mask, random_flexs, predicted_flexs)

        masks = get_masks(env, user_ids_np, target_flexs, device)
        current_state = prepare_agent_observation(obs)
        action_np = agent.select_action_batch(current_state, masks=masks, epsilon=action_epsilon)
        action_tensor = torch.tensor(action_np, device=device, dtype=torch.long)
        next_obs, _, _, _, info = env.step(action_tensor)

        accepted_np = info["accepted"].cpu().numpy()
        for b in range(num_envs):
            trip_metadata_list = env.pending_requests.get("trip_metadata", None)
            user_meta = None
            if trip_metadata_list is not None:
                md = trip_metadata_list
                if not isinstance(md, dict) and hasattr(md, "__len__"):
                    md = md[b] if b < len(md) else {}
                if hasattr(md, "data"):
                    md = md.data
                if isinstance(md, dict):
                    user_meta = md.get(int(user_ids_np[b]))

            online_data.append({
                "traveler_id": int(user_ids_np[b]),
                "action": int(action_np[b]),
                "accepted": int(accepted_np[b]),
                "trip_purpose": user_meta.get("trip_purpose") if user_meta else None,
                "departure_location": user_meta.get("departure_location") if user_meta else None,
                "arrival_location": user_meta.get("arrival_location") if user_meta else None,
                "departure_time_window": user_meta.get("departure_time_window") if user_meta else None,
                "arrival_time_window": user_meta.get("arrival_time_window") if user_meta else None,
            })

        obs = next_obs

    df_online = pd.DataFrame(list(online_data))
    df_online.to_csv("test_2.csv", index=False)
    #print(df_online)


def main():
    parser = argparse.ArgumentParser(description="Train PPO Agent for DVRP-TW")
    parser.add_argument("--episodes", type=int, default=320)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--customers", type=int, default=30)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints/meta_train_test")
    parser.add_argument("--log-dir", type=str, default="./runs/meta_train_test")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--solver-ckpt", type=str, default="./checkpoints/refined/best.pt")
    
    args = parser.parse_args()
    
    train(
        num_episodes=args.episodes,
        num_customers=args.customers,
        num_envs=args.num_envs,
        ckpt_dir=args.ckpt_dir,
        log_dir=args.log_dir,
        save_interval=10,
        log_interval=1,
        device=args.device,
        seed=args.seed,
        resume_path=args.resume,
        solver_ckpt=args.solver_ckpt,
    )

if __name__ == "__main__":
    main() #test_online_dataset()
