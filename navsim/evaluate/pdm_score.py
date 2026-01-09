import numpy as np
import numpy.typing as npt
from typing import List, Union, Sequence

from nuplan.common.actor_state.state_representation import StateSE2, TimePoint
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
    _get_fixed_timesteps,
    _se2_vel_acc_to_ego_state,
)

from navsim.common.dataclasses import PDMResults, Trajectory
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex
from navsim.planning.metric_caching.metric_cache import MetricCache


def transform_trajectory(pred_trajectory: Trajectory, initial_ego_state: EgoState) -> InterpolatedTrajectory:
    """
    Transform trajectory in global frame and return as InterpolatedTrajectory
    :param pred_trajectory: trajectory dataclass in ego frame
    :param initial_ego_state: nuPlan's ego state object
    :return: nuPlan's InterpolatedTrajectory
    """

    future_sampling = pred_trajectory.trajectory_sampling
    timesteps = _get_fixed_timesteps(initial_ego_state, future_sampling.time_horizon, future_sampling.interval_length)

    relative_poses = np.array(pred_trajectory.poses, dtype=np.float64)
    relative_states = [StateSE2.deserialize(pose) for pose in relative_poses]
    absolute_states = relative_to_absolute_poses(initial_ego_state.rear_axle, relative_states)

    # NOTE: velocity and acceleration ignored by LQR + bicycle model
    agent_states = [
        _se2_vel_acc_to_ego_state(
            state,
            [0.0, 0.0],
            [0.0, 0.0],
            timestep,
            initial_ego_state.car_footprint.vehicle_parameters,
        )
        for state, timestep in zip(absolute_states, timesteps)
    ]

    # NOTE: maybe make addition of initial_ego_state optional
    return InterpolatedTrajectory([initial_ego_state] + agent_states)


def get_trajectory_as_array(
    trajectory: InterpolatedTrajectory,
    future_sampling: TrajectorySampling,
    start_time: TimePoint,
) -> npt.NDArray[np.float64]:
    """
    Interpolated trajectory and return as numpy array
    :param trajectory: nuPlan's InterpolatedTrajectory object
    :param future_sampling: Sampling parameters for interpolation
    :param start_time: TimePoint object of start
    :return: Array of interpolated trajectory states.
    """

    times_s = np.arange(
        0.0,
        future_sampling.time_horizon + future_sampling.interval_length,
        future_sampling.interval_length,
    )
    times_s += start_time.time_s
    times_us = [int(time_s * 1e6) for time_s in times_s]
    times_us = np.clip(times_us, trajectory.start_time.time_us, trajectory.end_time.time_us)
    time_points = [TimePoint(time_us) for time_us in times_us]

    trajectory_ego_states: List[EgoState] = trajectory.get_state_at_times(time_points)

    return ego_states_to_state_array(trajectory_ego_states)


def pdm_score(
    metric_cache: MetricCache,
    model_trajectory: Trajectory,
    future_sampling: TrajectorySampling,
    simulator: PDMSimulator,
    scorer: PDMScorer,
) -> PDMResults:
    """
    Runs PDM-Score and saves results in dataclass.
    kept for compatibility with original code.
    """
    # Simply call the internal single scorer
    return _pdm_score_single(metric_cache, model_trajectory, future_sampling, simulator, scorer)


def _pdm_score_single(
    metric_cache: MetricCache,
    model_trajectory: Trajectory,
    future_sampling: TrajectorySampling,
    simulator: PDMSimulator,
    scorer: PDMScorer,
) -> PDMResults:
    """
    Internal function for scoring a single trajectory.
    """
    initial_ego_state = metric_cache.ego_state

    pdm_trajectory = metric_cache.trajectory
    pred_trajectory = transform_trajectory(model_trajectory, initial_ego_state)

    pdm_states, pred_states = (
        get_trajectory_as_array(pdm_trajectory, future_sampling, initial_ego_state.time_point),
        get_trajectory_as_array(pred_trajectory, future_sampling, initial_ego_state.time_point),
    )

    trajectory_states = np.concatenate([pdm_states[None, ...], pred_states[None, ...]], axis=0)

    simulated_states = simulator.simulate_proposals(trajectory_states, initial_ego_state)

    scores = scorer.score_proposals(
        simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
    )

    pred_idx = 1

    no_at_fault_collisions = scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, pred_idx]
    drivable_area_compliance = scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, pred_idx]

    ego_progress = scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, pred_idx]
    time_to_collision_within_bound = scorer._weighted_metrics[WeightedMetricIndex.TTC, pred_idx]
    comfort = scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, pred_idx]
    driving_direction_compliance = scorer._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION, pred_idx]

    score = scores[pred_idx]

    return PDMResults(
        no_at_fault_collisions,
        drivable_area_compliance,
        ego_progress,
        time_to_collision_within_bound,
        comfort,
        driving_direction_compliance,
        score,
    )


# === 新增的核心函数: 批量 PDM 打分 ===
def pdm_score_para(
    metric_cache: MetricCache,
    model_trajectory: Union[Trajectory, Sequence[Trajectory], np.ndarray],
    future_sampling: TrajectorySampling,
    simulator: PDMSimulator,
    scorer: PDMScorer,
) -> Union[PDMResults, List[PDMResults]]:
    """
    支持批量 Trajectory 输入的 PDM Score 函数。
    
    Args:
        metric_cache: 场景缓存
        model_trajectory: 可以是单个 Trajectory，也可以是 Trajectory 列表，或者是 numpy 数组 (N, T+1, 3)
        future_sampling: 采样参数
        simulator: PDM 仿真器
        scorer: PDM 打分器
    
    Returns:
        (List[PDMResults], simulated_predictions)
    """
    # 1. 如果是单条轨迹，回退到旧逻辑
    if isinstance(model_trajectory, Trajectory):
        # 为了接口统一，这里返回 (result, None)
        return _pdm_score_single(metric_cache, model_trajectory, future_sampling, simulator, scorer), None

    # 2. 解析批量输入
    if isinstance(model_trajectory, np.ndarray):
        # 假设输入 shape 为 (N, T+1, 3) -> 转为 Trajectory 对象列表
        traj_list = [Trajectory(model_trajectory[i]) for i in range(model_trajectory.shape[0])]
    else:
        # 已经是 list[Trajectory]
        traj_list = list(model_trajectory)

    N = len(traj_list)
    if N == 0:
        raise ValueError("Empty trajectory batch for PDM scoring.")

    initial_ego_state = metric_cache.ego_state
    pdm_trajectory = metric_cache.trajectory
    
    # 获取 GT/PDM 参考轨迹
    pdm_states = get_trajectory_as_array(pdm_trajectory, future_sampling, initial_ego_state.time_point)

    # 3. 将所有预测轨迹转换为状态数组 (N, T+1, StateDim)
    pred_states_batch = []
    for traj in traj_list:
        pred_world = transform_trajectory(traj, initial_ego_state)
        pred_states = get_trajectory_as_array(pred_world, future_sampling, initial_ego_state.time_point)
        pred_states_batch.append(pred_states)
    
    pred_states_batch = np.stack(pred_states_batch, axis=0)

    # 4. 拼接：第 0 条是 PDM 参考线(GT)，第 1~N 条是模型的预测
    # shape: (N+1, T+1, StateDim)
    trajectory_states = np.concatenate([pdm_states[None, ...], pred_states_batch], axis=0)

    # 5. 批量仿真 (Batch Simulation)
    # 这一步最耗时，但一次性做 N 条比循环做快得多
    simulated_states = simulator.simulate_proposals(trajectory_states, initial_ego_state)

    # 6. 批量打分 (Batch Scoring)
    scores = scorer.score_proposals(
        simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
    )

    # 7. 拆解结果
    # 注意：scores[0] 是参考轨迹的分数，我们只需要 models 的分数 (index 1 to N)
    results: List[PDMResults] = []
    for i in range(1, N + 1):
        results.append(
            PDMResults(
                scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, i],
                scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, i],
                scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, i],
                scorer._weighted_metrics[WeightedMetricIndex.TTC, i],
                scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, i],
                scorer._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION, i],
                scores[i],
            )
        )
    
    # 返回仿真后的轨迹状态（用于可视化或其他计算）
    sim_pred = simulated_states[1:]
    
    return results, sim_pred