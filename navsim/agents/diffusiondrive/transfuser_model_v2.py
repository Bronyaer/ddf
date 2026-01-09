from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import copy
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_backbone import TransfuserBackbone
from navsim.agents.diffusiondrive.transfuser_features import BoundingBox2DIndex
from navsim.common.enums import StateSE2Index
from diffusers.schedulers import DDIMScheduler
from navsim.agents.diffusiondrive.modules.conditional_unet1d import ConditionalUnet1D,SinusoidalPosEmb
import torch.nn.functional as F
from navsim.agents.diffusiondrive.modules.blocks import linear_relu_ln,bias_init_with_prob, gen_sineembed_for_position, GridSampleCrossBEVAttention
from navsim.agents.diffusiondrive.modules.multimodal_loss import LossComputer
from torch.nn import TransformerDecoder,TransformerDecoderLayer
from typing import Any, List, Dict, Optional, Union
# 导入MoE模块
from navsim.agents.diffusiondrive.moe import MoE

from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
from navsim.evaluate.pdm_score import pdm_score_para # 导入你上传的那个并行打分函数


import math
from diffusers.schedulers import DDIMScheduler
from diffusers.utils.torch_utils import randn_tensor

class DDIMScheduler_with_logprob(DDIMScheduler):
    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        eta: float = 0.0, # RL 训练时建议设为 > 0，增加探索性
        use_clipped_model_output: bool = False,
        generator=None,
        prev_sample: Optional[torch.FloatTensor] = None, #用于计算给定轨迹的概率
    ):
        # 1. 计算基本的 DDIM 参数 (Prev, Alpha, Beta...)
        # ... (保留原 DDIM 逻辑，简化展示核心) ...
        prev_timestep = timestep - self.config.num_train_timesteps // self.num_inference_steps
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else self.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t

        # 2. 预测 x_0 (pred_original_sample) 和 epsilon
        if self.config.prediction_type == "epsilon":
            pred_original_sample = (sample - beta_prod_t ** (0.5) * model_output) / alpha_prod_t ** (0.5)
            pred_epsilon = model_output
        elif self.config.prediction_type == "sample":
            pred_original_sample = model_output
            pred_epsilon = (sample - alpha_prod_t ** (0.5) * pred_original_sample) / beta_prod_t ** (0.5)

        # 3. Clip x_0
        if self.config.clip_sample:
            pred_original_sample = pred_original_sample.clamp(-1, 1)

        # 4. 计算方差 (Variance) 和 标准差 (Std Dev)
        # 这是一个关键点：RL 需要随机性(stochasticity)来构建概率分布
        variance = self._get_variance(timestep, prev_timestep)
        std_dev_t = eta * variance ** (0.5)

        # 5. 计算均值 (Mean of q(x_{t-1} | x_t, x_0))
        pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t**2).clamp(min=0) ** (0.5) * pred_epsilon
        prev_sample_mean = alpha_prod_t_prev ** (0.5) * pred_original_sample + pred_sample_direction

        # 6. 采样或计算 Log Prob
        if prev_sample is None:
            # Training/Inference: 采样下一步
            noise = randn_tensor(model_output.shape, generator=generator, device=model_output.device, dtype=model_output.dtype)
            prev_sample = prev_sample_mean + std_dev_t * noise
        
        # 7. [核心修改] 计算 Log Probability
        # 公式: log N(x; mean, var) = -0.5 * ((x - mean)/std)^2 - log(std) - 0.5 * log(2pi)
        # 为了数值稳定性，std_dev_t 不能太小
        std_dev_t_safe = torch.clamp(std_dev_t, min=1e-5)
        
        log_prob = (
            -0.5 * ((prev_sample.detach() - prev_sample_mean) ** 2) / (std_dev_t_safe ** 2)
            - torch.log(std_dev_t_safe)
            - 0.5 * math.log(2 * math.pi)
        )
        # 对维度求和 (Batch, Modes, 8, 3) -> (Batch, Modes)
        # 我们希望针对每一条轨迹计算一个总概率
        log_prob = log_prob.sum(dim=(-2, -1)) 

        return prev_sample, log_prob

class V2TransfuserModel(nn.Module):
    """Torch module for Transfuser."""

    def __init__(self, config: TransfuserConfig):
        """
        Initializes TransFuser torch module.
        :param config: global config dataclass of TransFuser.
        """

        super().__init__()

        self._query_splits = [
            1,
            config.num_bounding_boxes,
        ]

        self._config = config
        self._backbone = TransfuserBackbone(config)

        self._keyval_embedding = nn.Embedding(8**2 + 1, config.tf_d_model)  # 8x8 feature grid + trajectory
        self._query_embedding = nn.Embedding(sum(self._query_splits), config.tf_d_model)

        # usually, the BEV features are variable in size.
        self._bev_downscale = nn.Conv2d(512, config.tf_d_model, kernel_size=1)
        self._status_encoding = nn.Linear(4 + 2 + 2, config.tf_d_model)

        # 假设 config.trajectory_sampling 存在
        self.pdm_scorer = PDMScorer(config.trajectory_sampling, PDMScorerConfig())
        self.pdm_simulator = PDMSimulator(config.trajectory_sampling)
        self.future_sampling = config.trajectory_sampling

        self._bev_semantic_head = nn.Sequential(
            nn.Conv2d(
                config.bev_features_channels,
                config.bev_features_channels,
                kernel_size=(3, 3),
                stride=1,
                padding=(1, 1),
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                config.bev_features_channels,
                config.num_bev_classes,
                kernel_size=(1, 1),
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Upsample(
                size=(config.lidar_resolution_height // 2, config.lidar_resolution_width),
                mode="bilinear",
                align_corners=False,
            ),
        )

        tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self._tf_decoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)
        self._agent_head = AgentHead(
            num_agents=config.num_bounding_boxes,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
        )

        self._trajectory_head = TrajectoryHead(
            num_poses=config.trajectory_sampling.num_poses,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
            plan_anchor_path=config.plan_anchor_path,
            config=config,
        )
        self.bev_proj = nn.Sequential(
            *linear_relu_ln(256, 1, 1,320),
        )


    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]=None, metric_cache=None) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        camera_feature: torch.Tensor = features["camera_feature"]
        lidar_feature: torch.Tensor = features["lidar_feature"]
        status_feature: torch.Tensor = features["status_feature"]

        batch_size = status_feature.shape[0]

        bev_feature_upscale, bev_feature, _ = self._backbone(camera_feature, lidar_feature)
        cross_bev_feature = bev_feature_upscale
        bev_spatial_shape = bev_feature_upscale.shape[2:]
        concat_cross_bev_shape = bev_feature.shape[2:]
        bev_feature = self._bev_downscale(bev_feature).flatten(-2, -1)
        bev_feature = bev_feature.permute(0, 2, 1)
        status_encoding = self._status_encoding(status_feature)

        keyval = torch.concatenate([bev_feature, status_encoding[:, None]], dim=1)
        keyval += self._keyval_embedding.weight[None, ...]

        concat_cross_bev = keyval[:,:-1].permute(0,2,1).contiguous().view(batch_size, -1, concat_cross_bev_shape[0], concat_cross_bev_shape[1])
        # upsample to the same shape as bev_feature_upscale

        concat_cross_bev = F.interpolate(concat_cross_bev, size=bev_spatial_shape, mode='bilinear', align_corners=False)
        # concat concat_cross_bev and cross_bev_feature
        cross_bev_feature = torch.cat([concat_cross_bev, cross_bev_feature], dim=1)

        cross_bev_feature = self.bev_proj(cross_bev_feature.flatten(-2,-1).permute(0,2,1))
        cross_bev_feature = cross_bev_feature.permute(0,2,1).contiguous().view(batch_size, -1, bev_spatial_shape[0], bev_spatial_shape[1])
        query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        query_out = self._tf_decoder(query, keyval)

        bev_semantic_map = self._bev_semantic_head(bev_feature_upscale)
        trajectory_query, agents_query = query_out.split(self._query_splits, dim=1)

        output: Dict[str, torch.Tensor] = {"bev_semantic_map": bev_semantic_map}

        trajectory = self._trajectory_head(trajectory_query,agents_query, cross_bev_feature,bev_spatial_shape,status_encoding[:, None],targets=targets,global_img=None)
        # 原始的 Diffusion 训练输出 (用于计算 L1 Loss)
        trajectory_output = self._trajectory_head(
            trajectory_query, agents_query, cross_bev_feature, 
            bev_spatial_shape, status_encoding[:, None], 
            targets=targets, global_img=None
        )
        output.update(trajectory_output)

        # === 新增：RL 分支 ===
        # 仅在训练且开启 RL 配置时执行
        if self.training and getattr(self._config, 'use_rl_training', False):
        #if self.training: 
            rl_output = self._trajectory_head.forward_train_rl(
                trajectory_query, agents_query, cross_bev_feature,
                bev_spatial_shape, status_encoding[:, None],
                targets=targets,
                global_img=None,
                metric_cache=metric_cache
            )
            output.update(rl_output)
            
            # 将生成的轨迹放入 output，这就传给了 transfuser_loss.py
            output["generated_trajectory"] = rl_output["generated_trajectory"]
            # [MISSING! 必须加上这一行] 
            # 如果不加这行，Loss函数里 predictions["policy_log_prob"] 会报错或取不到值
            output["policy_log_prob"] = rl_output["policy_log_prob"]
        
        agents = self._agent_head(agents_query)
        output.update(agents)

        return output

class AgentHead(nn.Module):
    """Bounding box prediction head."""

    def __init__(
        self,
        num_agents: int,
        d_ffn: int,
        d_model: int,
    ):
        """
        Initializes prediction head.
        :param num_agents: maximum number of agents to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(AgentHead, self).__init__()

        self._num_objects = num_agents
        self._d_model = d_model
        self._d_ffn = d_ffn

        self._mlp_states = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, BoundingBox2DIndex.size()),
        )

        self._mlp_label = nn.Sequential(
            nn.Linear(self._d_model, 1),
        )

    def forward(self, agent_queries) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        agent_states = self._mlp_states(agent_queries)
        agent_states[..., BoundingBox2DIndex.POINT] = agent_states[..., BoundingBox2DIndex.POINT].tanh() * 32
        agent_states[..., BoundingBox2DIndex.HEADING] = agent_states[..., BoundingBox2DIndex.HEADING].tanh() * np.pi

        agent_labels = self._mlp_label(agent_queries).squeeze(dim=-1)

        return {"agent_states": agent_states, "agent_labels": agent_labels}

class DiffMotionPlanningRefinementModule(nn.Module):
    def __init__(
        self,
        embed_dims=256,
        ego_fut_ts=8,
        ego_fut_mode=20,
        if_zeroinit_reg=True,
    ):
        super(DiffMotionPlanningRefinementModule, self).__init__()
        self.embed_dims = embed_dims
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.plan_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2),
            nn.Linear(embed_dims, 1),
        )
        self.plan_reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, ego_fut_ts * 3),
        )
        self.if_zeroinit_reg = False

        self.init_weight()

    def init_weight(self):
        if self.if_zeroinit_reg:
            nn.init.constant_(self.plan_reg_branch[-1].weight, 0)
            nn.init.constant_(self.plan_reg_branch[-1].bias, 0)

        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.plan_cls_branch[-1].bias, bias_init)
    def forward(
        self,
        traj_feature,
    ):
        bs, ego_fut_mode, _ = traj_feature.shape

        # 6. get final prediction
        traj_feature = traj_feature.view(bs, ego_fut_mode,-1)
        plan_cls = self.plan_cls_branch(traj_feature).squeeze(-1)
        traj_delta = self.plan_reg_branch(traj_feature)
        plan_reg = traj_delta.reshape(bs,ego_fut_mode, self.ego_fut_ts, 3)

        return plan_reg, plan_cls
class ModulationLayer(nn.Module):

    def __init__(self, embed_dims: int, condition_dims: int):
        super(ModulationLayer, self).__init__()
        self.if_zeroinit_scale=False
        self.embed_dims = embed_dims
        self.scale_shift_mlp = nn.Sequential(
            nn.Mish(),
            nn.Linear(condition_dims, embed_dims*2),
        )
        self.init_weight()

    def init_weight(self):
        if self.if_zeroinit_scale:
            nn.init.constant_(self.scale_shift_mlp[-1].weight, 0)
            nn.init.constant_(self.scale_shift_mlp[-1].bias, 0)

    def forward(
        self,
        traj_feature,
        time_embed,
        global_cond=None,
        global_img=None,
    ):
        if global_cond is not None:
            global_feature = torch.cat([
                    global_cond, time_embed
                ], axis=-1)
        else:
            global_feature = time_embed
        if global_img is not None:
            global_img = global_img.flatten(2,3).permute(0,2,1).contiguous()
            global_feature = torch.cat([
                    global_img, global_feature
                ], axis=-1)
        
        scale_shift = self.scale_shift_mlp(global_feature)
        scale,shift = scale_shift.chunk(2,dim=-1)
        traj_feature = traj_feature * (1 + scale) + shift
        return traj_feature

class GatedMultiheadAttention(nn.Module):
    """
    实现了论文中的 Gated Attention (SDPA Elementwise G1 Variant)。
    在 SDPA 输出后、Output Projection 之前加入 Sigmoid 门控。
    """
    def __init__(self, embed_dim, num_heads, dropout=0.0, batch_first=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        # 1. 定义 Q, K, V 投影
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        # 2. [新增] 门控投影层 (Gating Projection)
        # 对应论文公式: Gate = Sigmoid(X * W_theta)
        self.gate_proj = nn.Linear(embed_dim, embed_dim)

        # 3. 输出投影 (W_O)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None):
        # 调整维度以适应 Multi-head 计算
        if self.batch_first:
            batch_size, seq_len, _ = query.shape
        else:
            seq_len, batch_size, _ = query.shape
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        # 投影 Q, K, V
        # Shape: (B, Seq_Len, Num_Heads, Head_Dim)
        q = self.q_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 使用 PyTorch 高效实现 SDPA (Scaled Dot-Product Attention)
        # attn_output shape: (B, Num_Heads, Seq_Len, Head_Dim)
        attn_output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )

        # =========== [核心修改] Gated Attention Logic ===========
        # 1. 计算门控分数 (基于输入的 Query)
        # Paper: "applying a head-specific sigmoid gate after the SDPA" [cite: 14]
        # gate shape: (B, Seq_Len, Embed_Dim) -> (B, Seq_Len, Num_Heads, Head_Dim) -> (B, Num_Heads, Seq_Len, Head_Dim)
        gate_score = torch.sigmoid(self.gate_proj(query))
        gate_score = gate_score.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 2. 执行门控乘法 (Element-wise multiplication)
        # 对应公式: Y' = Y * sigmoid(X * W)
        attn_output = attn_output * gate_score
        # ======================================================

        # 合并多头 (Concat)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim)

        # 最终线性输出 (W_O)
        # 论文指出 Gated 必须在这一步之前完成，否则效果不佳
        output = self.out_proj(attn_output)

        if not self.batch_first:
            output = output.transpose(0, 1)

        # 为了兼容 nn.MultiheadAttention 的返回签名，返回 (output, weights=None)
        return output, None

class CustomTransformerDecoderLayer(nn.Module):
    def __init__(self, 
                 num_poses,
                 d_model,
                 d_ffn,
                 config,
                 ):
        super().__init__()
        self.dropout = nn.Dropout(0.1)
        self.dropout1 = nn.Dropout(0.1)
        self.cross_bev_attention = GridSampleCrossBEVAttention(
            config.tf_d_model,
            config.tf_num_head,
            num_points=num_poses,
            config=config,
            in_bev_dims=256,
        )
        
        self.cross_agent_attention = GatedMultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.cross_ego_attention = GatedMultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        '''
        self.cross_agent_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.cross_ego_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self.ffn = nn.Sequential(
            nn.Linear(config.tf_d_model, config.tf_d_ffn),
            nn.ReLU(),
            nn.Linear(config.tf_d_ffn, config.tf_d_model),
        )
        '''
        # 使用MoE替换传统FFN
        self.ffn = MoE(
            d_model=config.tf_d_model,
            num_experts=config.moe_num_experts,
            top_k=config.moe_top_k,
            d_ff=config.tf_d_ffn,
            act_cfg=nn.ReLU(inplace=True),
            ffn_dropout=config.moe_dropout,
            load_balance_loss_weight=config.load_balance_loss_weight
        )
       
        self.norm1 = nn.LayerNorm(config.tf_d_model)
        self.norm2 = nn.LayerNorm(config.tf_d_model)
        self.norm3 = nn.LayerNorm(config.tf_d_model)
        self.time_modulation = ModulationLayer(config.tf_d_model,256)
        self.task_decoder = DiffMotionPlanningRefinementModule(
            embed_dims=config.tf_d_model,
            ego_fut_ts=num_poses,
            ego_fut_mode=20,
        )

    def forward(self, 
                traj_feature, 
                noisy_traj_points, 
                bev_feature, 
                bev_spatial_shape, 
                agents_query, 
                ego_query, 
                time_embed, 
                status_encoding,
                global_img=None):

        

        traj_feature = self.cross_bev_attention(traj_feature,noisy_traj_points,bev_feature,bev_spatial_shape)
        traj_feature = traj_feature + self.dropout(self.cross_agent_attention(traj_feature, agents_query,agents_query)[0])
        traj_feature = self.norm1(traj_feature)
        
        # traj_feature = traj_feature + self.dropout(self.self_attn(traj_feature, traj_feature, traj_feature)[0])

        # 4.5 cross attention with  ego query
        traj_feature = traj_feature + self.dropout1(self.cross_ego_attention(traj_feature, ego_query,ego_query)[0])
        traj_feature = self.norm2(traj_feature)
        
        # 4.6 feedforward network
        #ffn_output, moe_loss = self.ffn(traj_feature)
        traj_feature = self.norm3(self.ffn(traj_feature))
        
        moe_loss = getattr(self.ffn, "moe_load_balance_loss", 0.0)  
        # 获取 RL 需要的 Log Prob (需要在 moe.py 里先实现 last_selected_log_probs 的记录)
        # 如果 moe.py 还没改好，这里给个默认值防止报错
        moe_log_prob = getattr(self.ffn, "last_selected_log_probs", torch.tensor(0.0, device=traj_feature.device))

        # 4.8 modulate with time steps
        traj_feature = self.time_modulation(traj_feature, time_embed, global_cond=None, global_img=global_img)
    
        # 4.9 predict the offset & heading
        poses_reg, poses_cls = self.task_decoder(traj_feature) #bs,20,8,3; bs,20
        poses_reg[...,:2] = poses_reg[...,:2] + noisy_traj_points
        poses_reg[..., StateSE2Index.HEADING] = poses_reg[..., StateSE2Index.HEADING].tanh() * np.pi

        return poses_reg, poses_cls, moe_loss, moe_log_prob
        
def _get_clones(module, N):
    # FIXME: copy.deepcopy() is not defined on nn.module
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class CustomTransformerDecoder(nn.Module):
    def __init__(
        self, 
        decoder_layer, 
        num_layers,
        norm=None,
    ):
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
    
    def forward(self, 
                traj_feature, 
                noisy_traj_points, 
                bev_feature, 
                bev_spatial_shape, 
                agents_query, 
                ego_query, 
                time_embed, 
                status_encoding,
                global_img=None):
        poses_reg_list = []
        poses_cls_list = []
        moe_loss_list = []
        moe_log_prob_list = []
        traj_points = noisy_traj_points
        for mod in self.layers:
            
            poses_reg, poses_cls, moe_loss, moe_log_prob = mod(
                traj_feature, 
                traj_points, 
                bev_feature, 
                bev_spatial_shape, 
                agents_query, 
                ego_query, 
                time_embed, 
                status_encoding,
                global_img)

            poses_reg_list.append(poses_reg)
            poses_cls_list.append(poses_cls)
            moe_loss_list.append(moe_loss)
            moe_log_prob_list.append(moe_log_prob)
            traj_points = poses_reg[...,:2].clone().detach()
        # 计算总MoE损失
        total_moe_loss = None
        if moe_loss_list:
            total_moe_loss = sum(moe_loss_list)
        
        total_moe_log_prob = sum(moe_log_prob_list) if moe_log_prob_list else 0.0

        return poses_reg_list, poses_cls_list, total_moe_loss, total_moe_log_prob

class TrajectoryHead(nn.Module):
    """Trajectory prediction head."""

    def __init__(self, num_poses: int, d_ffn: int, d_model: int, plan_anchor_path: str,config: TransfuserConfig):
        """
        Initializes trajectory head.
        :param num_poses: number of (x,y,θ) poses to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(TrajectoryHead, self).__init__()

        self._num_poses = num_poses
        self._d_model = d_model
        self._d_ffn = d_ffn
        self.diff_loss_weight = 2.0
        self.ego_fut_mode = 20
        '''
        self.diffusion_scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_schedule="scaled_linear",
            prediction_type="sample",
        )
        '''
        # [修改] 使用新的 Scheduler
        self.diffusion_scheduler = DDIMScheduler_with_logprob(
            num_train_timesteps=1000,
            beta_schedule="scaled_linear",
            prediction_type="sample",
        )

        plan_anchor = np.load(plan_anchor_path)

        self.plan_anchor = nn.Parameter(
            torch.tensor(plan_anchor, dtype=torch.float32),
            requires_grad=False,
        ) # 20,8,2
        self.plan_anchor_encoder = nn.Sequential(
            *linear_relu_ln(d_model, 1, 1,512),
            nn.Linear(d_model, d_model),
        )
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.Mish(),
            nn.Linear(d_model * 4, d_model),
        )

        diff_decoder_layer = CustomTransformerDecoderLayer(
            num_poses=num_poses,
            d_model=d_model,
            d_ffn=d_ffn,
            config=config,
        )
        self.diff_decoder = CustomTransformerDecoder(diff_decoder_layer, 2)

        self.loss_computer = LossComputer(config)
    def norm_odo(self, odo_info_fut):
        odo_info_fut_x = odo_info_fut[..., 0:1]
        odo_info_fut_y = odo_info_fut[..., 1:2]
        odo_info_fut_head = odo_info_fut[..., 2:3]

        odo_info_fut_x = 2*(odo_info_fut_x + 1.2)/56.9 -1
        odo_info_fut_y = 2*(odo_info_fut_y + 20)/46 -1
        odo_info_fut_head = 2*(odo_info_fut_head + 2)/3.9 -1
        return torch.cat([odo_info_fut_x, odo_info_fut_y, odo_info_fut_head], dim=-1)
    def denorm_odo(self, odo_info_fut):
        odo_info_fut_x = odo_info_fut[..., 0:1]
        odo_info_fut_y = odo_info_fut[..., 1:2]
        odo_info_fut_head = odo_info_fut[..., 2:3]

        odo_info_fut_x = (odo_info_fut_x + 1)/2 * 56.9 - 1.2
        odo_info_fut_y = (odo_info_fut_y + 1)/2 * 46 - 20
        odo_info_fut_head = (odo_info_fut_head + 1)/2 * 3.9 - 2
        return torch.cat([odo_info_fut_x, odo_info_fut_y, odo_info_fut_head], dim=-1)
    def forward(self, ego_query, agents_query, bev_feature,bev_spatial_shape,status_encoding, targets=None,global_img=None) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""
        if self.training:
            return self.forward_train(ego_query, agents_query, bev_feature,bev_spatial_shape,status_encoding,targets,global_img)
        else:
            return self.forward_test(ego_query, agents_query, bev_feature,bev_spatial_shape,status_encoding,global_img)


    def forward_train(self, ego_query,agents_query,bev_feature,bev_spatial_shape,status_encoding, targets=None,global_img=None) -> Dict[str, torch.Tensor]:
        bs = ego_query.shape[0]
        device = ego_query.device
        # 1. add truncated noise to the plan anchor
        plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs,1,1,1)
        odo_info_fut = self.norm_odo(plan_anchor)
        timesteps = torch.randint(
            0, 50,
            (bs,), device=device
        )
        noise = torch.randn(odo_info_fut.shape, device=device)
        noisy_traj_points = self.diffusion_scheduler.add_noise(
            original_samples=odo_info_fut,
            noise=noise,
            timesteps=timesteps,
        ).float()
        noisy_traj_points = torch.clamp(noisy_traj_points, min=-1, max=1)
        noisy_traj_points = self.denorm_odo(noisy_traj_points)

        ego_fut_mode = noisy_traj_points.shape[1]
        # 2. proj noisy_traj_points to the query
        traj_pos_embed = gen_sineembed_for_position(noisy_traj_points,hidden_dim=64)
        traj_pos_embed = traj_pos_embed.flatten(-2)
        traj_feature = self.plan_anchor_encoder(traj_pos_embed)
        traj_feature = traj_feature.view(bs,ego_fut_mode,-1)
        # 3. embed the timesteps
        time_embed = self.time_mlp(timesteps)
        time_embed = time_embed.view(bs,1,-1)


        # 4. begin the stacked decoder
        poses_reg_list, poses_cls_list, moe_loss, _ = self.diff_decoder(traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding,global_img)

        trajectory_loss_dict = {}
        ret_traj_loss = 0
        for idx, (poses_reg, poses_cls) in enumerate(zip(poses_reg_list, poses_cls_list)):
            trajectory_loss = self.loss_computer(poses_reg, poses_cls, targets, plan_anchor)
            trajectory_loss_dict[f"trajectory_loss_{idx}"] = trajectory_loss
            ret_traj_loss += trajectory_loss

        mode_idx = poses_cls_list[-1].argmax(dim=-1)
        mode_idx = mode_idx[...,None,None,None].repeat(1,1,self._num_poses,3)
        best_reg = torch.gather(poses_reg_list[-1], 1, mode_idx).squeeze(1)
        
        # 将MoE损失添加到返回结果中
        return {"trajectory": best_reg,
        "trajectory_loss":ret_traj_loss,
        "trajectory_loss_dict":trajectory_loss_dict,
        "moe_loss": moe_loss}

    def forward_test(self, ego_query,agents_query,bev_feature,bev_spatial_shape,status_encoding,global_img) -> Dict[str, torch.Tensor]:
        step_num = 2
        bs = ego_query.shape[0]
        device = ego_query.device
        self.diffusion_scheduler.set_timesteps(1000, device)
        step_ratio = 20 / step_num
        roll_timesteps = (np.arange(0, step_num) * step_ratio).round()[::-1].copy().astype(np.int64)
        roll_timesteps = torch.from_numpy(roll_timesteps).to(device)


        # 1. add truncated noise to the plan anchor
        plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs,1,1,1)
        img = self.norm_odo(plan_anchor)
        noise = torch.randn(img.shape, device=device)
        trunc_timesteps = torch.ones((bs,), device=device, dtype=torch.long) * 8
        img = self.diffusion_scheduler.add_noise(original_samples=img, noise=noise, timesteps=trunc_timesteps)
        noisy_trajs = self.denorm_odo(img)
        ego_fut_mode = img.shape[1]
        for k in roll_timesteps[:]:
            x_boxes = torch.clamp(img, min=-1, max=1)
            noisy_traj_points = self.denorm_odo(x_boxes)

            # 2. proj noisy_traj_points to the query
            traj_pos_embed = gen_sineembed_for_position(noisy_traj_points,hidden_dim=64)
            traj_pos_embed = traj_pos_embed.flatten(-2)
            traj_feature = self.plan_anchor_encoder(traj_pos_embed)
            traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

            timesteps = k
            if not torch.is_tensor(timesteps):
                # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
                timesteps = torch.tensor([timesteps], dtype=torch.long, device=img.device)
            elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
                timesteps = timesteps[None].to(img.device)
            
            # 3. embed the timesteps
            timesteps = timesteps.expand(img.shape[0])
            time_embed = self.time_mlp(timesteps)
            time_embed = time_embed.view(bs,1,-1)

            # 4. begin the stacked decoder
            poses_reg_list, poses_cls_list, moe_loss, _ = self.diff_decoder(traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding,global_img)
            poses_reg = poses_reg_list[-1]
            poses_cls = poses_cls_list[-1]
            x_start = poses_reg[...,:2]
            x_start = self.norm_odo(x_start)
            # === [修复] 适配自定义 Scheduler 的返回格式 ===
            output_step = self.diffusion_scheduler.step(
                model_output=x_start,
                timestep=k,
                sample=img
            )
            
            # 判断返回类型
            if isinstance(output_step, tuple):
                img = output_step[0] # 取 prev_sample，忽略 log_prob
            else:
                img = output_step.prev_sample
            # ==========================================
        mode_idx = poses_cls.argmax(dim=-1)
        
        mode_idx = mode_idx[...,None,None,None].repeat(1,1,self._num_poses,3)
        best_reg = torch.gather(poses_reg, 1, mode_idx).squeeze(1)
        return {"trajectory": best_reg,
                "moe_loss": moe_loss}
    # === 将此方法添加到 TrajectoryHead 类中 ===
    def forward_train_rl(self, ego_query, agents_query, bev_feature, bev_spatial_shape, status_encoding, targets=None, global_img=None, metric_cache=None) -> Dict[str, torch.Tensor]:
        """
        RL 专用前向传播：
        在训练模式下执行完整的 Diffusion 采样，并保留梯度以便更新 MoE Gate。
        """
        bs = ego_query.shape[0]
        device = ego_query.device

        # 1. 设置采样步数
        # 保持较小的 step_num (如 2) 以防止显存爆炸 (OOM)，因为我们需要保留梯度图
        step_num = 2 
        self.diffusion_scheduler.set_timesteps(1000, device) 
        step_ratio = 20 / step_num 
        roll_timesteps = (np.arange(0, step_num) * step_ratio).round()[::-1].copy().astype(np.int64)
        roll_timesteps = torch.from_numpy(roll_timesteps).to(device)

        # 2. 初始化纯噪声
        plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs, 1, 1, 1)
        img = self.norm_odo(plan_anchor)
        noise = torch.randn(img.shape, device=device)
        
        trunc_timesteps = torch.ones((bs,), device=device, dtype=torch.long) * 8 
        img = self.diffusion_scheduler.add_noise(original_samples=img, noise=noise, timesteps=trunc_timesteps)
        
        ego_fut_mode = img.shape[1]
        
        # 用于收集每一步的 MoE Log Prob
        all_moe_log_probs = []
        all_traj_log_probs = [] # 存储轨迹的 Log Prob

        with torch.enable_grad():
        # 3. 循环去噪 (Sampling Loop)
        # ！！！关键修改：这里去掉了 torch.no_grad() ！！！
        # 我们需要梯度流过 MoE 的 Gate 才能进行 RL 训练
            for k in roll_timesteps[:]:
                x_boxes = torch.clamp(img, min=-1, max=1)
                noisy_traj_points = self.denorm_odo(x_boxes)

                # Embedding
                traj_pos_embed = gen_sineembed_for_position(noisy_traj_points, hidden_dim=64)
                traj_pos_embed = traj_pos_embed.flatten(-2)
                traj_feature = self.plan_anchor_encoder(traj_pos_embed)
                traj_feature = traj_feature.view(bs, ego_fut_mode, -1)

                # Time Embedding
                timesteps = k
                if not torch.is_tensor(timesteps):
                    timesteps = torch.tensor([timesteps], dtype=torch.long, device=img.device)
                elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
                    timesteps = timesteps[None].to(img.device)
                timesteps = timesteps.expand(img.shape[0])
                time_embed = self.time_mlp(timesteps).view(bs, 1, -1)

                # Decoder Forward
                # 注意：请确保你的 diff_decoder 和 decoder_layer 已经修改过，可以返回第4个参数 moe_log_prob
                # 如果你的 decoder 只返回 3 个值，这里会报错
                poses_reg_list, poses_cls_list, moe_loss, moe_log_prob = self.diff_decoder(
                    traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape, 
                    agents_query, ego_query, time_embed, status_encoding, global_img
                )
            
                # 收集 Log Prob
                # 如果 decoder 还是返回 3 个值，你需要去修改 decoder 的代码
                if moe_log_prob is not None:
                    all_moe_log_probs.append(moe_log_prob)

                # Step
                poses_reg = poses_reg_list[-1]
                x_start = poses_reg[..., :2] 
                x_start = self.norm_odo(x_start)
            
                # Scheduler Step 
                # 注意：虽然我们在计算图里，但这一步通常不会有参数需要更新
                output_step = self.diffusion_scheduler.step(
                    model_output=x_start,
                    timestep=k,
                    sample=img,
                    eta=0.5 # RL 必须有随机性，否则 LogProb 无意义
                )
                #img = output_step.prev_sample

                # [关键修正] 收集轨迹生成的 Log Prob
                # 如果你的 Scheduler 没有返回第2个值，请确保使用了我上一条回答中的 DDIMScheduler_with_logprob
                step_log_prob = output_step[1] if isinstance(output_step, tuple) else getattr(output_step, 'log_prob', None)
                
                # 如果 scheduler 返回的是 tuple (prev_sample, log_prob)
                if isinstance(output_step, tuple):
                    img, step_log_prob = output_step
                else:
                    # 如果是标准 scheduler 返回的对象
                    img = output_step.prev_sample
                    step_log_prob = getattr(output_step, 'log_prob', None)
                
                if step_log_prob is not None:
                    all_traj_log_probs.append(step_log_prob)
        # 4. 整理输出
        final_traj = self.denorm_odo(img) # [B, Modes, T, 3]
        # === [补回缺失部分] B. 聚合 Trajectory Log Prob ===
        if len(all_traj_log_probs) > 0:
            # 将每一步的概率相加 (log p(x0...xt) = sum log p(xt|xt+1))
            # [Batch, Modes]
            traj_log_prob_sum = torch.stack(all_traj_log_probs, dim=-1).sum(dim=-1) 
        else:
            traj_log_prob_sum = torch.zeros((bs, ego_fut_mode), device=device)
        # ===============================================
        # A. 聚合 MoE Log Prob
        # [修复] 确保 moe_log_prob_sum 无论如何都被定义
        if len(all_moe_log_probs) > 0:
            moe_log_prob_sum = torch.stack(all_moe_log_probs).mean(dim=0)
            # === [修复] 强制形状匹配 ===
            # 如果形状是 [B]，扩展为 [B, 1]
            if moe_log_prob_sum.shape == (bs,):
                moe_log_prob_sum = moe_log_prob_sum.view(bs, 1)
            
            # 如果形状是 [B, 64] 或其他不匹配的形状，尝试对其求平均以获得 [B, 1]
            # 这里假设 MoE 的 log prob 是每个 sample 一个值，或者是每个 token 一个值
            if moe_log_prob_sum.shape[0] == bs and moe_log_prob_sum.shape[1] != ego_fut_mode:
                # 比如 [B, 64] -> [B, 1]
                moe_log_prob_sum = moe_log_prob_sum.mean(dim=1, keepdim=True)
            
            # 最终广播到 [B, 20]
            if moe_log_prob_sum.shape[1] == 1:
                moe_log_prob_sum = moe_log_prob_sum.expand(-1, ego_fut_mode)
        else:
            # 如果没有收集到 log prob，给一个全 0 的 Tensor，保持维度一致
            moe_log_prob_sum = torch.zeros((bs, ego_fut_mode), device=device)

        rl_loss = torch.tensor(0.0, device=device)
        avg_reward = 0.0
        policy_log_prob = traj_log_prob_sum + moe_log_prob_sum.detach()
        if targets is not None:
            rl_loss, avg_reward = self.compute_rl_loss(
                generated_traj=final_traj,
                traj_log_prob=traj_log_prob_sum,  # 传入单独的 Traj Prob
                moe_log_prob=moe_log_prob_sum,    # 传入单独的 MoE Prob
                targets=targets,
                metric_cache=metric_cache
            )
        return {
            "generated_trajectory": final_traj, 
            "policy_log_prob": policy_log_prob,
            "moe_loss": moe_loss,
            "loss": rl_loss, 
            "reward": torch.tensor(avg_reward)
        }
    
    def compute_rl_loss(self, generated_traj, traj_log_prob, moe_log_prob, targets, metric_cache):
        """
        generated_traj: (B, M, T, 3) - 预测轨迹
        traj_log_prob: (B, M)
        moe_log_prob: (B, M)
        targets: GT (用于计算 L2 辅助奖励)
        metric_cache: list[MetricCache] (必须从 DataLoader 传入，长度为 B)
        """
        B, M, T, C = generated_traj.shape
        device = generated_traj.device
        
        # === 1. 计算 PDM Score (主要奖励) ===
        # 必须切断梯度，因为 PDM 是不可导的仿真环境
        gen_traj_np = generated_traj.detach().cpu().numpy() # (B, M, T, 3)
        
        batch_pdm_scores = []
        
        # 遍历 Batch 中的每一个样本 (因为 metric_cache 是逐个样本的)
        for b in range(B):
            if metric_cache is None or metric_cache[b] is None:
                # Fallback: 如果没有 cache (例如 debug 模式)，给个默认分
                batch_pdm_scores.append(np.zeros(M))
                continue
                
            # 调用 pdm_score.py 中的 pdm_score_para
            # 注意：pdm_score_para 接受 (M, T, 3) 的 numpy 数组
            # 它返回 (List[PDMResults], sim_pred)
            results, _ = pdm_score_para(
                metric_cache[b],
                gen_traj_np[b],      # 单个样本的 M 条轨迹
                self.future_sampling,
                self.pdm_simulator,
                self.pdm_scorer
            )
            
            # 提取分数
            # results[i].score 是综合得分 (0~1)
            # 你也可以提取 specific components: 
            # results[i].no_at_fault_collisions (0 或 1)
            # results[i].drivable_area_compliance (0 或 1)
            scores = [res.score for res in results] 
            batch_pdm_scores.append(scores)
            
        # 转回 Tensor: (B, M)
        pdm_rewards = torch.tensor(batch_pdm_scores, device=device, dtype=torch.float32)

        # === 2. 计算 Dense Reward (辅助 L2 奖励) ===
        # 仅靠 PDM Score 可能比较稀疏 (撞了就是0，没撞就是1)，前期很难训。
        # 我们保留一点点 L2 距离奖励作为引导 (Shaping Reward)。
        gt_traj = targets['trajectory'].unsqueeze(1).repeat(1, M, 1, 1)
        dist = torch.norm(generated_traj[..., :2] - gt_traj[..., :2], dim=-1).mean(dim=-1)
        l2_reward = -dist
        
        # === 3. 组合总 Reward ===
        # 权重建议：PDM 是核心，L2 是辅助
        # 例如: Reward = 2.0 * PDM_Score + 0.1 * L2_Reward
        # 这样如果发生碰撞 (PDM=0), Reward 会显著下降
        total_rewards = 0.5 * pdm_rewards + 2.0 * l2_reward
        
        # === 4. 计算 Advantage (标准化) ===
        # 对每个 Sample 的 M 条轨迹做归一化，找出相对优秀的轨迹
        mean_reward = total_rewards.mean(dim=1, keepdim=True)
        std_reward = total_rewards.std(dim=1, keepdim=True) + 1e-8
        advantages = (total_rewards - mean_reward) / std_reward
        
        # 截断 Advantage 防止梯度爆炸
        advantages = torch.clamp(advantages, min=-3.0, max=3.0)

        # === 5. Policy Gradient Loss ===
        loss_traj = - (traj_log_prob * advantages).mean()
        loss_moe = - (moe_log_prob * advantages).mean()
        policy_log_prob = traj_log_prob + moe_log_prob
        entropy_loss = -policy_log_prob.mean()
        # MoE 往往需要更大的 lr 或者 loss weight 才能动
        total_rl_loss = loss_traj + 8.0 * loss_moe - 0.01 * entropy_loss
        
        return total_rl_loss, total_rewards.mean().item()
