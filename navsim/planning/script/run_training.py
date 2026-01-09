from typing import Tuple
from pathlib import Path
import logging

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import CacheOnlyDataset, Dataset
from navsim.planning.training.agent_lightning_module import AgentLightningModule

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def build_datasets(cfg: DictConfig, agent: AbstractAgent) -> Tuple[Dataset, Dataset]:
    """
    Builds training and validation datasets from omega config
    :param cfg: omegaconf dictionary
    :param agent: interface of agents in NAVSIM
    :return: tuple for training and validation dataset
    """
    train_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if train_scene_filter.log_names is not None:
        train_scene_filter.log_names = [
            log_name for log_name in train_scene_filter.log_names if log_name in cfg.train_logs
        ]
    else:
        train_scene_filter.log_names = cfg.train_logs

    val_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if val_scene_filter.log_names is not None:
        val_scene_filter.log_names = [log_name for log_name in val_scene_filter.log_names if log_name in cfg.val_logs]
    else:
        val_scene_filter.log_names = cfg.val_logs

    data_path = Path(cfg.navsim_log_path)
    sensor_blobs_path = Path(cfg.sensor_blobs_path)

    train_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        scene_filter=train_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    val_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        scene_filter=val_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    train_data = Dataset(
        scene_loader=train_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    val_data = Dataset(
        scene_loader=val_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    return train_data, val_data


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for training an agent.
    :param cfg: omegaconf dictionary
    """

    pl.seed_everything(cfg.seed, workers=True)
    logger.info(f"Global Seed set to {cfg.seed}")

    logger.info(f"Path where all results are stored: {cfg.output_dir}")

    logger.info("Building Agent")
    agent: AbstractAgent = instantiate(cfg.agent)
    # -----------------------------------------------------------------------
    # ### === [新增] RL 微调逻辑开始 ===
    # 说明: 这段逻辑负责在 RL 阶段加载 SFT 权重并冻结感知层
    # 假设你的 agent 配置 (TransfuserConfig) 中已经有了 load_from 和 freeze_backbone 字段
    # 如果 cfg.agent 是多层嵌套结构，请根据实际 YAML 结构调整路径，这里假设 agent 内部有个 config 属性或者直接作为参数
    
    # 尝试获取配置，兼容不同的 Hydra 结构
    agent_config = getattr(cfg.agent, 'config', cfg.agent) # 适配可能的嵌套结构
    
    load_from = getattr(agent_config, 'load_from', None)
    freeze_backbone = getattr(agent_config, 'freeze_backbone', False)

    # 1. 加载预训练权重
    if load_from is not None:
        logger.info(f"[RL-Finetune] Loading pretrained weights from: {load_from}")
        checkpoint = torch.load(load_from, map_location="cpu")
        
        # 处理 Checkpoint 里的 state_dict 键名不匹配问题
        # 通常 Lightning 保存的键名是 "state_dict"，且包含 "agent." 或 "_model." 前缀
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint # 假设是直接 save(model.state_dict())
            
        new_state_dict = {}
        for k, v in state_dict.items():
            # 移除 Lightning 可能引入的前缀，让它能匹配到 agent._model
            # 这里的逻辑是剥洋葱：先把 agent. 剥掉，再把 _model. 剥掉
            if k.startswith("agent."):
                k = k[6:] 
            if k.startswith("_model."):
                k = k[7:]
            # 有可能还有 module. (DDP)
            if k.startswith("module."):
                k = k[7:]
            new_state_dict[k] = v
        
        # 加载到 agent 内部的模型 (通常 NavSim 的 agent 把 torch module 放在 self._model)
        if hasattr(agent, "_model"):
            msg = agent._model.load_state_dict(new_state_dict, strict=False)
            logger.info(f"[RL-Finetune] Weights loaded. Result: {msg}")
        else:
            logger.warning("[RL-Finetune] Agent does not have '_model' attribute, skipping weight load!")

    # 2. 冻结 Backbone 参数
    if freeze_backbone:
        logger.info("[RL-Finetune] Freezing Backbone parameters...")
        if hasattr(agent, "_model"):
            for name, param in agent._model.named_parameters():
                # 先默认冻结所有
                param.requires_grad = False
                
                # 只解冻 Decoder, Head, MoE 等规划相关的层
                # 请根据你 V2TransfuserModel 里的实际层名称进行调整
                # 关键词: _tf_decoder, _trajectory_head, _agent_head, moe
                if any(x in name for x in ['_tf_decoder', '_trajectory_head', '_agent_head', 'moe']):
                    param.requires_grad = True
                    # logger.debug(f"Unfrozen: {name}") # 调试用
            
            # 打印统计信息
            trainable_params = sum(p.numel() for p in agent._model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in agent._model.parameters())
            logger.info(f"[RL-Finetune] Trainable Params: {trainable_params} / {total_params} ({(trainable_params/total_params):.1%})")
        else:
            logger.warning("[RL-Finetune] Agent does not have '_model' attribute, skipping freeze!")
            
    # ### === [新增] RL 微调逻辑结束 ===
    # -----------------------------------------------------------------------
    logger.info("Building Lightning Module")
    lightning_module = AgentLightningModule(
        agent=agent,
    )

    if cfg.use_cache_without_dataset:
        logger.info("Using cached data without building SceneLoader")
        assert (
            not cfg.force_cache_computation
        ), "force_cache_computation must be False when using cached data without building SceneLoader"
        assert (
            cfg.cache_path is not None
        ), "cache_path must be provided when using cached data without building SceneLoader"
        train_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.train_logs,
        )
        val_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.val_logs,
        )
    else:
        logger.info("Building SceneLoader")
        train_data, val_data = build_datasets(cfg, agent)

    logger.info("Building Datasets")
    train_dataloader = DataLoader(train_data, **cfg.dataloader.params, shuffle=True)
    logger.info("Num training samples: %d", len(train_data))
    val_dataloader = DataLoader(val_data, **cfg.dataloader.params, shuffle=False)
    logger.info("Num validation samples: %d", len(val_data))

    logger.info("Building Trainer")
    trainer = pl.Trainer(**cfg.trainer.params, callbacks=agent.get_training_callbacks())

    logger.info("Starting Training")
    trainer.fit(
        model=lightning_module,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )


if __name__ == "__main__":
    main()
