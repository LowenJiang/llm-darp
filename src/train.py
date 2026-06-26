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
