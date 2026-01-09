from typing import Dict
from scipy.optimize import linear_sum_assignment

import torch
import torch.nn.functional as F

from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_features import BoundingBox2DIndex

def compute_progress_reward(pred_traj, gt_traj):
    # pred_traj: [B, Modes, T, 3] -> 取最好的那个 mode 或 mean
    # 简化处理：假设 pred_traj 已经是最好的 mode 或者我们在外部做了 gather
    if pred_traj.ndim == 4:
        # 这里假设取第一个 mode 或者需要在外部处理好
        pred_traj = pred_traj[:, 0] 
    
    # 1. 距离误差奖励 (Imitation Reward)
    # 越接近 GT，奖励越高。使用 exponential kernel 限制在 (0, 1] 之间
    l2_dist = torch.norm(pred_traj[..., :2] - gt_traj[..., :2], dim=-1).mean(dim=-1)
    # alpha 控制敏感度，误差 1m 时 reward 衰减程度
    reward_imitation = torch.exp(-0.5 * l2_dist) 
    
    # 2. 移动惩罚修正 (防止红灯惩罚)
    gt_move = torch.norm(gt_traj[..., -1, :2] - gt_traj[..., 0, :2], dim=-1)
    pred_move = torch.norm(pred_traj[..., -1, :2] - pred_traj[..., 0, :2], dim=-1)
    
    # 如果 GT 没动 (waiting)，但 Pred 动了 (>2m)，给予惩罚
    is_waiting = gt_move < 1.0
    moved_while_waiting = (pred_move > 2.0)
    penalty_safety = torch.zeros_like(reward_imitation)
    penalty_safety[is_waiting & moved_while_waiting] = -1.0 # 强惩罚
    
    total_reward = reward_imitation + penalty_safety
    return total_reward

def transfuser_loss(
    targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor], config: TransfuserConfig
):
    """
    Transfuser 损失函数 (兼容 RL 和 IL 模式)
    """
    
    # 1. 轨迹 L1 Loss (监督学习)
    # [修改] 增加判断：仅当有确定性轨迹输出时才计算 L1 Loss
    trajectory_loss = torch.tensor(0.0, device=predictions.get('trajectory', predictions.get('generated_trajectory')).device)
    if "trajectory" in predictions:
        if "trajectory_loss" in predictions:
            trajectory_loss = predictions["trajectory_loss"]
        else:
            trajectory_loss = F.l1_loss(predictions["trajectory"], targets["trajectory"])

    # 2. 辅助任务 Loss (检测与分割)
    # 如果模型冻结了 Backbone，通常这些 Loss 不需要反向传播，但计算一下用于 Log 也没问题
    if "agent_states" in predictions:
        agent_class_loss, agent_box_loss = _agent_loss(targets, predictions, config)
    else:
        agent_class_loss, agent_box_loss = 0.0, 0.0

    if "bev_semantic_map" in predictions:
        bev_semantic_loss = F.cross_entropy(
            predictions["bev_semantic_map"], targets["bev_semantic_map"].long()
        )
    else:
        bev_semantic_loss = 0.0

    # 3. Diffusion Loss
    if 'diffusion_loss' in predictions:
        diffusion_loss = predictions['diffusion_loss']
    else:
        diffusion_loss = 0.0
    
    # 4. MoE Loss (负载均衡)
    if 'moe_loss' in predictions and predictions['moe_loss'] is not None:
        moe_loss = predictions['moe_loss']
    else:
        moe_loss = 0.0

    # ================== [关键修改] RL Loss 逻辑 ==================
    rl_loss = torch.tensor(0.0, device=trajectory_loss.device)
    
    # 情况 A: 模型内部已经计算了 RL Loss (推荐，我们上一步就是这么改的)
    if "loss" in predictions: 
        rl_loss = predictions["loss"]
        
    # 情况 B: 模型只输出了轨迹，需要在这里算 (备用逻辑)
    elif "generated_trajectory" in predictions and "policy_log_prob" in predictions:
        # 这里保留你原有的逻辑作为 fallback，但在新架构下通常不会跑到这里
        gen_traj = predictions["generated_trajectory"]
        gt_traj = targets["trajectory"]
        log_prob = predictions["policy_log_prob"]
        
        with torch.no_grad():
            # 调用你文件里定义的 reward 函数
            reward_sample = compute_safety_aware_reward(gen_traj, gt_traj, targets.get('bev_semantic_map'), config)
            reward_mean = reward_sample.mean()
            # advantage = (reward_sample - reward_mean) / (reward_sample.std() + 1e-8)
            # 简单去均值
            advantage = reward_sample - reward_mean
            
        rl_loss = - (advantage * log_prob).mean()
    # ==========================================================

    # 5. 总 Loss 聚合
    # 注意：在 RL 模式下，trajectory_loss 和 diffusion_loss 可能为 0，这符合预期
    loss = (
        config.trajectory_weight * trajectory_loss
        + config.diff_loss_weight * diffusion_loss
        + config.agent_class_weight * agent_class_loss
        + config.agent_box_weight * agent_box_loss
        + config.bev_semantic_weight * bev_semantic_loss
        + config.moe_loss_weight * moe_loss 
        + config.rl_weight * rl_loss 
    )

    loss_dict = {
        'loss': loss,
        'trajectory_loss': config.trajectory_weight * trajectory_loss,
        'diffusion_loss': config.diff_loss_weight * diffusion_loss,
        'agent_class_loss': config.agent_class_weight * agent_class_loss,
        'agent_box_loss': config.agent_box_weight * agent_box_loss,
        'bev_semantic_loss': config.bev_semantic_weight * bev_semantic_loss,
        'moe_loss': moe_loss,
        'rl_loss': rl_loss
    }
    
    if "trajectory_loss_dict" in predictions:
        trajectory_loss_dict = predictions["trajectory_loss_dict"]
        loss_dict.update(trajectory_loss_dict)

    return loss_dict
'''
def transfuser_loss(
    targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor], config: TransfuserConfig
):
    """
    Helper function calculating complete loss of Transfuser
    :param targets: dictionary of name tensor pairings
    :param predictions: dictionary of name tensor pairings
    :param config: global Transfuser config
    :return: combined loss value
    """
    # import ipdb; ipdb.set_trace()
    if "trajectory_loss" in predictions:
        trajectory_loss = predictions["trajectory_loss"]
    else:
        trajectory_loss = F.l1_loss(predictions["trajectory"], targets["trajectory"])
    agent_class_loss, agent_box_loss = _agent_loss(targets, predictions, config)
    bev_semantic_loss = F.cross_entropy(
        predictions["bev_semantic_map"], targets["bev_semantic_map"].long()
    )
    if 'diffusion_loss' in predictions:
        diffusion_loss = predictions['diffusion_loss']
    else:
        diffusion_loss = 0
    
    # 处理MoE负载均衡损失
    if 'moe_loss' in predictions and predictions['moe_loss'] is not None:
        moe_loss = predictions['moe_loss']
    else:
        moe_loss = 0

    # ================== 新增：RL / Score-Aware Loss 逻辑 ==================
    rl_loss = torch.tensor(0.0, device=predictions['trajectory'].device)
    
    # 检查是否有由 forward_train_rl 生成的轨迹
    if "generated_trajectory" in predictions:
        # [B, Modes, T, 3] -> 通常 RL 训练时只看 xy, 或者 Modes=1
        gen_traj = predictions["generated_trajectory"] 
        gt_traj = targets["trajectory"] # [B, T, 3]
        log_prob = predictions["policy_log_prob"] # 带梯度的！

        # 1. 计算 Reward (不带梯度)
        with torch.no_grad():
            #reward = compute_progress_reward(gen_traj, gt_traj)
            reward_sample = compute_safety_aware_reward(gen_traj, gt_traj, targets.get('bev_semantic_map'), config)
            # 标准化 Reward (减去均值除以方差)，这是 RL 训练稳定的关键技巧
            #reward = (reward - reward.mean()) / (reward.std() + 1e-8)
            # 2. 计算 Baseline (这里用 Batch Mean 近似 Greedy baseline，因为跑两次模型太慢)
            # 如果你有资源，最好在 model 里 forward 两次，一次 noise=0
            # 妥协方案：使用 Advantage = (Reward - Mean_Reward) / Std_Reward
            
            # 使用更稳健的 Advantage 计算
            reward_mean = reward_sample.mean()
            reward_std = reward_sample.std() + 1e-8
            advantage = (reward_sample - reward_mean) / reward_mean # 使用相对提升率
            
            # 截断 Advantage 防止梯度爆炸
            advantage = torch.clamp(advantage, min=-2.0, max=2.0)
        # 1. 这里调用你的打分函数 (暂时用 L2 距离模拟打分，跑通后再换成 NavSim API)
        # 假设生成了多条，我们对所有 Modes 取平均或取最优
        # gen_traj: (B, 20, 8, 3), gt_traj: (B, 8, 3)
        
        # 计算生成轨迹与 GT 的距离 (越小越好)
        error = torch.norm(gen_traj[..., :2] - gt_traj.unsqueeze(1)[..., :2], dim=-1).mean(dim=-1).mean(dim=-1) # [B]
        
        # 构造 Reward: 误差越小，奖励越高 (0~1之间)
        reward = torch.exp(-error)
        
        # 2. 构造 Loss: 我们希望 Reward 高的样本，其生成的概率/权重越大
        # 这里用一个简单的 Trick: 用 Reward 来加权原本的 Trajectory Loss (Reward-Weighted Regression)
        # 或者仅仅作为一个观察指标 logging 出来
        
        # 为了让梯度能够回传，我们必须把 Reward 和某些带梯度的项结合
        # 但因为 gen_traj 是 no_grad 生成的，我们无法直接优化 gen_traj。
        # 所以目前的策略通常是：用 Reward 更新 MoE 的 Gating Network (MoE Loss)
        
        # === 简单起见，我们先做一个“反向惩罚” ===
        # 如果生成的轨迹太差 (Reward 低)，我们加大 MoE 的负载均衡惩罚，迫使它探索其他专家
        # 这只是一个示例逻辑
       # rl_loss = (1.0 - reward).mean() * 0.1 # 作为一个辅助 Loss
        rl_loss = - (reward * log_prob).mean()
    # ====================================================================

    loss = (
        config.trajectory_weight * trajectory_loss
        + config.diff_loss_weight * diffusion_loss
        + config.agent_class_weight * agent_class_loss
        + config.agent_box_weight * agent_box_loss
        + config.bev_semantic_weight * bev_semantic_loss
        + config.moe_loss_weight * moe_loss  # 添加MoE损失到总损失
        + config.rl_weight * rl_loss # 记得把 rl_loss 加进去，权重可以放在 config 里
    )
    loss_dict = {
        'loss': loss,
        'trajectory_loss': config.trajectory_weight*trajectory_loss,
        'diffusion_loss': config.diff_loss_weight*diffusion_loss,
        'agent_class_loss': config.agent_class_weight*agent_class_loss,
        'agent_box_loss': config.agent_box_weight*agent_box_loss,
        'bev_semantic_loss': config.bev_semantic_weight*bev_semantic_loss,
        'moe_loss': moe_loss,  # 记录MoE损失
        'rl_loss': rl_loss # 记录一下
    }
    if "trajectory_loss_dict" in predictions:
        trajectory_loss_dict = predictions["trajectory_loss_dict"]
        loss_dict.update(trajectory_loss_dict)
    # import ipdb; ipdb.set_trace()
    return loss_dict
'''

def _agent_loss(
    targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor], config: TransfuserConfig
):
    """
    Hungarian matching loss for agent detection
    :param targets: dictionary of name tensor pairings
    :param predictions: dictionary of name tensor pairings
    :param config: global Transfuser config
    :return: detection loss
    """

    gt_states, gt_valid = targets["agent_states"], targets["agent_labels"]
    pred_states, pred_logits = predictions["agent_states"], predictions["agent_labels"]

    if config.latent:
        rad_to_ego = torch.arctan2(
            gt_states[..., BoundingBox2DIndex.Y],
            gt_states[..., BoundingBox2DIndex.X],
        )

        in_latent_rad_thresh = torch.logical_and(
            -config.latent_rad_thresh <= rad_to_ego,
            rad_to_ego <= config.latent_rad_thresh,
        )
        gt_valid = torch.logical_and(in_latent_rad_thresh, gt_valid)

    # save constants
    batch_dim, num_instances = pred_states.shape[:2]
    num_gt_instances = gt_valid.sum()
    num_gt_instances = num_gt_instances if num_gt_instances > 0 else num_gt_instances + 1

    ce_cost = _get_ce_cost(gt_valid, pred_logits)
    l1_cost = _get_l1_cost(gt_states, pred_states, gt_valid)

    cost = config.agent_class_weight * ce_cost + config.agent_box_weight * l1_cost
    cost = cost.cpu()

    indices = [linear_sum_assignment(c) for i, c in enumerate(cost)]
    matching = [
        (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
        for i, j in indices
    ]
    idx = _get_src_permutation_idx(matching)

    pred_states_idx = pred_states[idx]
    gt_states_idx = torch.cat([t[i] for t, (_, i) in zip(gt_states, indices)], dim=0)

    pred_valid_idx = pred_logits[idx]
    gt_valid_idx = torch.cat([t[i] for t, (_, i) in zip(gt_valid, indices)], dim=0).float()

    l1_loss = F.l1_loss(pred_states_idx, gt_states_idx, reduction="none")
    l1_loss = l1_loss.sum(-1) * gt_valid_idx
    l1_loss = l1_loss.view(batch_dim, -1).sum() / num_gt_instances

    ce_loss = F.binary_cross_entropy_with_logits(pred_valid_idx, gt_valid_idx, reduction="none")
    ce_loss = ce_loss.view(batch_dim, -1).mean()

    return ce_loss, l1_loss


@torch.no_grad()
def _get_ce_cost(gt_valid: torch.Tensor, pred_logits: torch.Tensor) -> torch.Tensor:
    """
    Function to calculate cross-entropy cost for cost matrix.
    :param gt_valid: tensor of binary ground-truth labels
    :param pred_logits: tensor of predicted logits of neural net
    :return: bce cost matrix as tensor
    """

    # NOTE: numerically stable BCE with logits
    # https://github.com/pytorch/pytorch/blob/c64e006fc399d528bb812ae589789d0365f3daf4/aten/src/ATen/native/Loss.cpp#L214
    gt_valid_expanded = gt_valid[:, :, None].detach().float()  # (b, n, 1)
    pred_logits_expanded = pred_logits[:, None, :].detach()  # (b, 1, n)

    max_val = torch.relu(-pred_logits_expanded)
    helper_term = max_val + torch.log(
        torch.exp(-max_val) + torch.exp(-pred_logits_expanded - max_val)
    )
    ce_cost = (1 - gt_valid_expanded) * pred_logits_expanded + helper_term  # (b, n, n)
    ce_cost = ce_cost.permute(0, 2, 1)

    return ce_cost


@torch.no_grad()
def _get_l1_cost(
    gt_states: torch.Tensor, pred_states: torch.Tensor, gt_valid: torch.Tensor
) -> torch.Tensor:
    """
    Function to calculate L1 cost for cost matrix.
    :param gt_states: tensor of ground-truth bounding boxes
    :param pred_states: tensor of predicted bounding boxes
    :param gt_valid: mask of binary ground-truth labels
    :return: l1 cost matrix as tensor
    """

    gt_states_expanded = gt_states[:, :, None, :2].detach()  # (b, n, 1, 2)
    pred_states_expanded = pred_states[:, None, :, :2].detach()  # (b, 1, n, 2)
    l1_cost = gt_valid[..., None].float() * (gt_states_expanded - pred_states_expanded).abs().sum(
        dim=-1
    )
    l1_cost = l1_cost.permute(0, 2, 1)
    return l1_cost


def _get_src_permutation_idx(indices):
    """
    Helper function to align indices after matching
    :param indices: matched indices
    :return: permuted indices
    """
    # permute predictions following indices
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx

# 伪代码：放在 transfuser_loss.py 中
'''
def compute_navsim_proxy_reward(pred_traj, map_api, ego_state):
    """
    pred_traj: [B, T, 3] (x, y, heading)
    """
    # 1. 碰撞惩罚 (Collision Penalty)
    # NavSim 有提供 get_drivable_area_map() 或类似 API
    # 检查轨迹点是否在可行驶区域外 (Off-road)
    is_off_road = check_off_road(pred_traj, map_api) 
    
    # 2. 激进惩罚 (Jerk/Acc Penalty)
    acc = ... # 计算加速度
    is_aggressive = torch.abs(acc) > 5.0
    
    # 3. 构造 Reward
    # 基础分 1.0，撞了扣 10 分，太激进扣 1 分
    reward = 1.0 
    reward -= 10.0 * is_off_road.float()
    reward -= 1.0 * is_aggressive.float()
    
    return reward
# 将 transfuser_loss.py 末尾的 compute_navsim_proxy_reward 替换为：
'''
'''
def compute_navsim_proxy_reward(pred_traj, gt_traj):
    """
    简易版 Reward 计算（安全模式）：
    越接近 GT，奖励越高。范围 (0, 1]
    pred_traj: [B, T, 3]
    gt_traj: [B, T, 3]
    """
    # 计算欧氏距离 (只看 x, y)
    dist = torch.norm(pred_traj[..., :2] - gt_traj[..., :2], dim=-1).mean(dim=-1)
    
    # 奖励函数：距离越小，奖励越大
    # exp(-error) 是强化学习中常用的把 error 转 reward 的技巧
    reward = torch.exp(-dist)
    
    return reward
'''
def get_pixel_coords(traj, config):
    """
    将物理坐标 (米) 转换为 BEV 像素坐标
    traj: [..., 2] (x, y)
    return: [..., 2] (row, col)
    """
    # 获取配置参数
    H, W = config.bev_pixel_height, config.bev_pixel_width
    # 注意：NavSim/NuPlan 坐标系通常 x 前 y 左，或者 x 东 y 北
    # 这里我们使用 config 中的范围进行归一化
    min_x, max_x = config.lidar_min_x, config.lidar_max_x
    min_y, max_y = config.lidar_min_y, config.lidar_max_y

    x = traj[..., 0]
    y = traj[..., 1]

    # 1. 归一化到 [0, 1]
    norm_x = (x - min_x) / (max_x - min_x)
    norm_y = (y - min_y) / (max_y - min_y)

    # 2. 映射到像素坐标 (注意边界截断)
    #通常 BEV 图片 row 对应 x (或者 y，取决于你的 encoder 实现)
    # TransFuser 标准实现中：H (row) 对应 x, W (col) 对应 y
    pixel_row = (norm_x * H).long().clamp(0, H - 1)
    pixel_col = (norm_y * W).long().clamp(0, W - 1)

    return pixel_row, pixel_col

def compute_safety_aware_reward(pred_traj, gt_traj, bev_map, config):
    """
    增强版 Reward：基于地图的碰撞检测 + 模仿奖励
    pred_traj: [B, M, T, 3] (x, y, heading)
    gt_traj:   [B, T, 3]
    bev_map:   [B, H, W] (值为 class index)
    """
    B, M, T, _ = pred_traj.shape
    device = pred_traj.device
    
    # === 1. 基础模仿奖励 (Imitation Reward) ===
    # 目的：保证大方向是对的，不要乱跑
    # [B, M, T, 2] - [B, 1, T, 2]
    dist = torch.norm(pred_traj[..., :2] - gt_traj.unsqueeze(1)[..., :2], dim=-1).mean(dim=-1) # [B, M]
    reward_imitation = torch.exp(-0.5 * dist) # 范围 (0, 1]

    # === 2. 基于 BEV 地图的碰撞与出界检测 ===
    # 只有当 bev_map 存在时才计算，否则只给模仿奖励
    if bev_map is not None:
        # 展平以便批量处理: [B*M*T, 2]
        flat_traj = pred_traj[..., :2].reshape(-1, 2)
        
        # 获取像素坐标
        pixel_row, pixel_col = get_pixel_coords(flat_traj, config)
        
        # 准备地图数据: [B, H, W] -> 扩展到 [B, M, T] 对齐
        # 我们需要知道每个轨迹点对应的 batch index
        batch_indices = torch.arange(B, device=device).unsqueeze(1).unsqueeze(2).expand(-1, M, T).reshape(-1)
        
        # 从地图中采样语义类别
        # bev_map[b, row, col]
        sampled_classes = bev_map[batch_indices, pixel_row, pixel_col] # [B*M*T]
        sampled_classes = sampled_classes.view(B, M, T)

        # 定义危险类别 (根据你的 Config)
        # 1: Road, 2: Walkway, 3: Centerline
        # 4: Static Obj, 5: Vehicles, 6: Pedestrians
        # 注意：这里的 bev_map 必须是 int 类型的 class map (0-6)
        
        # A. 碰撞惩罚 (Collision Penalty)
        # 撞车(5) 或 撞人(6) 或 撞静态物体(4)
        is_collision = (sampled_classes == 5) | (sampled_classes == 6) | (sampled_classes == 4)
        # 只要轨迹中有一个点撞了，整条轨迹就废了
        collision_count = is_collision.float().sum(dim=-1) # [B, M]
        # 惩罚逻辑：撞一次扣 2 分，上不封顶 (或者是 -10 的 one-off penalty)
        penalty_collision = -2.0 * collision_count 

        # B. 出界惩罚 (Off-road Penalty)
        # 如果不是路(1) 且 不是路口(1) 且 不是其他合法区域
        # 简单起见：如果 index == 0 (背景) 或者是人行道(2) 认为出界
        is_off_road = (sampled_classes == 0) | (sampled_classes == 2)
        off_road_count = is_off_road.float().sum(dim=-1)
        penalty_off_road = -0.1 * off_road_count

    else:
        penalty_collision = torch.zeros_like(reward_imitation)
        penalty_off_road = torch.zeros_like(reward_imitation)

    # === 3. 动力学惩罚 (Kinematics Penalty) ===
    # 防止蛇形走位 (Jerk / Curvature)
    # 计算一阶差分 (速度向量)
    vel = pred_traj[:, :, 1:, :2] - pred_traj[:, :, :-1, :2]
    # 计算二阶差分 (加速度向量)
    acc = vel[:, :, 1:, :] - vel[:, :, :-1, :]
    # 计算急加减速 (L2 norm)
    acc_mag = torch.norm(acc, dim=-1).mean(dim=-1) # [B, M]
    penalty_comfort = -0.05 * acc_mag

    # === 4. 总分聚合 ===
    # 权重建议：安全第一，模仿第二，舒适第三
    total_reward = (
        1.0 * reward_imitation + 
        1.0 * penalty_collision +  # 这个最重要，系数隐含在 -2.0 里了
        1.0 * penalty_off_road + 
        1.0 * penalty_comfort
    )

    # 如果有多个 mode，我们通常对所有 mode 的 reward 取平均，
    # 或者如果你的 RL 算法是针对 specific sample 的，直接返回 [B, M] 即可
    # 你的 Loss 函数里是 `(advantage * log_prob).mean()`，这里需要返回 [B, M]
    
    return total_reward