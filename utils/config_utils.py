import habitat
from habitat.config.read_write import read_write
from omegaconf import OmegaConf
from habitat.config.default_structured_configs import (
    CollisionsMeasurementConfig,
    FogOfWarConfig,
    TopDownMapMeasurementConfig,
)
from pathlib import Path

_UTILS_DIR = Path(__file__).parent
_REPO_DIR = _UTILS_DIR.parent
DATA_PATH = str(_REPO_DIR / "data") + "/"

_HABITAT_PKG = Path(habitat.__file__).parent
HM3D_CONFIG_PATH = str(_HABITAT_PKG / "config/benchmark/nav/objectnav/objectnav_hm3d.yaml")

def hm3d_config(path: str = HM3D_CONFIG_PATH, stage: str = "val", episodes=200):
    habitat_config = habitat.get_config(path)
    with read_write(habitat_config):
        habitat_config.habitat.dataset.split = stage
        habitat_config.habitat.dataset.scenes_dir = DATA_PATH + "scene_datasets/"
        habitat_config.habitat.dataset.data_path = (
            DATA_PATH + "objectnav_hm3d_v2/val/content/{split}.json.gz"
        )
        habitat_config.habitat.simulator.scene_dataset = (
            DATA_PATH
            + "scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json"
        )
        habitat_config.habitat.environment.iterator_options.num_episode_sample = (
            episodes
        )
        habitat_config.habitat.environment.iterator_options.shuffle = False
        habitat_config.habitat.task.measurements.update(
            {
                "top_down_map": TopDownMapMeasurementConfig(
                    map_padding=3,
                    map_resolution=1024,
                    draw_source=True,
                    draw_border=True,
                    draw_shortest_path=False,
                    draw_view_points=True,
                    draw_goal_positions=True,
                    draw_goal_aabbs=True,
                    fog_of_war=FogOfWarConfig(
                        draw=True,
                        visibility_dist=5.0,
                        fov=90,
                    ),
                ),
                "collisions": CollisionsMeasurementConfig(),
            }
        )
        habitat_config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.max_depth = (
            3.5
        )
        habitat_config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.normalize_depth = (
            False
        )
        habitat_config.habitat.task.measurements.success.success_distance = 1.0
    return habitat_config


def goat_bench_config(scene: str, goat_split: str = "val_seen", episodes: int = -1):
    import sys as _sys
    goat_bench_path = str(_REPO_DIR / "third_party/goat-bench")
    if goat_bench_path not in _sys.path:
        _sys.path.insert(0, goat_bench_path)

    import goat_bench.dataset.goat_dataset
    import goat_bench.task.goat_task
    import goat_bench.task.simulator
    import goat_bench.measurements.nav

    from typing import Any as _Any
    from habitat.core.simulator import Simulator as _Simulator
    from habitat.core.registry import registry as _registry
    from habitat.utils.visualizations import maps as _maps
    from goat_bench.measurements.nav import GoatTopDownMap as _GoatTopDownMap

    import numpy as _np

    if not getattr(goat_bench_config, "_topdown_registered", False):
        @_registry.register_measure(name="FrontierGoatTopDownMap")
        class FrontierGoatTopDownMap(_GoatTopDownMap):

            def __init__(self, sim: _Simulator, config, *args: _Any, **kwargs: _Any):
                super().__init__(sim, config, *args, **kwargs)
                self._active_subtask_idx = 0
                self._goal_markers = []
                self._trail_vals = None

            def _collect_subtask_goals(self, episode, subtask_idx):
                markers = []
                if subtask_idx >= len(episode.goals):
                    return markers
                super_goals = episode.goals[subtask_idx]
                if not super_goals:
                    return markers
                if type(super_goals[0]) != dict:
                    super_goals = super_goals[0]

                h, w = self._top_down_map.shape[0], self._top_down_map.shape[1]
                for goal in super_goals:
                    if self._config.draw_view_points and goal.get("view_points"):
                        for vp in goal["view_points"]:
                            pos = vp["agent_state"]["position"]
                            t_x, t_y = _maps.to_grid(pos[2], pos[0], (h, w), sim=self._sim)
                            markers.append((t_x, t_y, _maps.MAP_VIEW_POINT_INDICATOR))
                    if self._config.draw_goal_positions:
                        pos = goal["position"]
                        t_x, t_y = _maps.to_grid(pos[2], pos[0], (h, w), sim=self._sim)
                        markers.append((t_x, t_y, _maps.MAP_TARGET_POINT_INDICATOR))
                return markers

            def _stamp_goals(self):
                p = self.point_padding
                h, w = self._top_down_map.shape[0], self._top_down_map.shape[1]
                for t_x, t_y, pt in self._goal_markers:
                    xs = slice(max(t_x - p, 0), min(t_x + p + 1, h))
                    ys = slice(max(t_y - p, 0), min(t_y + p + 1, w))
                    self._top_down_map[xs, ys] = pt

            def _draw_goals_view_points(self, episode):
                self._goal_markers = self._collect_subtask_goals(episode, 0)

            def _draw_goals_positions(self, episode):
                pass

            def reset_metric(self, episode, *args: _Any, **kwargs: _Any):
                self._trail_vals = None
                self._active_subtask_idx = 0
                super().reset_metric(episode, *args, **kwargs)

            def update_metric(self, episode, action, *args: _Any, **kwargs: _Any):
                task = kwargs.get("task")
                if task is not None and hasattr(task, "active_subtask_idx"):
                    if task.active_subtask_idx != self._active_subtask_idx:
                        self._active_subtask_idx = task.active_subtask_idx
                        self._goal_markers = self._collect_subtask_goals(
                            episode, self._active_subtask_idx)
                super().update_metric(episode, action, *args, **kwargs)
                if (
                    self._trail_vals is None
                    or self._trail_vals.shape != self._top_down_map.shape
                ):
                    self._trail_vals = _np.zeros_like(self._top_down_map)
                tm = self._top_down_map >= 10
                self._trail_vals[tm] = self._top_down_map[tm]
                self._stamp_goals()
                keep = self._trail_vals >= 10
                self._top_down_map[keep] = self._trail_vals[keep]

        goat_bench_config._topdown_registered = True

    from dataclasses import dataclass as _dataclass
    from habitat.config.default_structured_configs import (
        ActionConfig as _ActionConfig,
        MeasurementConfig as _MeasurementConfig,
    )

    @_dataclass
    class _NavmeshSettings:
        agent_max_climb: float = 0.20
        cell_height: float = 0.20

    @_dataclass
    class GoatDistanceToGoalConfig(_MeasurementConfig):
        type: str = "GoatDistanceToGoal"
        distance_to: str = "VIEW_POINTS"

    @_dataclass
    class GoatSuccessConfig(_MeasurementConfig):
        type: str = "GoatSuccess"
        success_distance: float = 0.25

    @_dataclass
    class GoatSPLConfig(_MeasurementConfig):
        type: str = "GoatSPL"

    @_dataclass
    class SubtaskStopActionConfig(_ActionConfig):
        type: str = "SubtaskStopAction"

    @_dataclass
    class GoatTopDownMapConfig(TopDownMapMeasurementConfig):
        type: str = "FrontierGoatTopDownMap"
        draw_shortest_path: bool = False
        max_episode_steps: int = 500

    config = hm3d_config(stage=scene, episodes=episodes)

    with read_write(config):
        config.habitat.environment.max_episode_steps = 5000

        config.habitat.simulator.type = "GOATSim-v0"

        OmegaConf.set_struct(config.habitat.simulator, False)
        config.habitat.simulator.navmesh_settings = OmegaConf.structured(_NavmeshSettings())
        OmegaConf.set_struct(config.habitat.simulator, True)

        config.habitat.environment.iterator_options.num_episode_sample = -1
        config.habitat.environment.iterator_options.shuffle = False
        config.habitat.environment.iterator_options.cycle = False

        config.habitat.dataset.type = "Goat-v1"
        config.habitat.dataset.split = scene
        config.habitat.dataset.data_path = (
            DATA_PATH + f"goat_bench/hm3d/v1/{goat_split}/content/{{split}}.json.gz"
        )

        config.habitat.task.type = "Goat-v1"
        config.habitat.task.success_measure = "success"

        config.habitat.task.actions["subtask_stop"] = SubtaskStopActionConfig()

        config.habitat.task.measurements["distance_to_goal"] = GoatDistanceToGoalConfig()
        config.habitat.task.measurements["success"] = GoatSuccessConfig(success_distance=0.25)
        config.habitat.task.measurements["spl"] = GoatSPLConfig()
        config.habitat.task.measurements["top_down_map"] = GoatTopDownMapConfig()
        for _key in ["soft_spl", "distance_to_goal_reward"]:
            if _key in config.habitat.task.measurements:
                del config.habitat.task.measurements[_key]

        if "objectgoal_sensor" in config.habitat.task.lab_sensors:
            del config.habitat.task.lab_sensors["objectgoal_sensor"]

    return config
