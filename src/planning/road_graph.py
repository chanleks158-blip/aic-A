"""车道级有向拓扑图路由与平滑变道轨迹生成器（基于附件五 RoadInfo/LaneInfo 建模）。

核心作用：
1. 解决 11变道 / 12辅路 / 13环岛 / 14左超 / 26汇入 / 27切出 中“必须抵达指定终点车道”
   的强约束（走错同向相邻车道不视为结束场景，会直接耗至超时 0 分）；
2. 利用余弦/五次多项式横向过渡生成曲率连续变道轨迹，防止猛打方向触发 |a| > 5m/s²。
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from src.driving.geometry import Waypoint2D, distance_2d, resample_polyline


@dataclass
class LaneGraphNode:
    """对齐附件五 2.4 LaneInfo 与 2.7 RoadInfo 的离线车道节点。"""

    lane_id: str
    road_id: str
    centerline_xy: List[Tuple[float, float]]
    width_m: float = 3.5
    left_lane_id: Optional[str] = None
    right_lane_id: Optional[str] = None
    successor_lane_ids: List[str] = field(default_factory=list)
    left_crossable: bool = True   # 虚线为 True，单实线/双黄线为 False
    right_crossable: bool = True
    is_auxiliary_or_ramp: bool = False


class LaneTopologyGraph:
    """支持前驱/后继连通与合法虚线变道代价的车道级有向图路由器。"""

    def __init__(self, lanes: Sequence[LaneGraphNode]) -> None:
        self.lanes: Dict[str, LaneGraphNode] = {lane.lane_id: lane for lane in lanes}

    def find_closest_lane_id(self, x: float, y: float) -> str:
        if not self.lanes:
            raise ValueError("车道图为空")
        best_id = ""
        best_d2 = float("inf")
        for lid, node in self.lanes.items():
            for px, py in node.centerline_xy:
                d2 = (px - x) ** 2 + (py - y) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_id = lid
        return best_id

    def _lane_length(self, lane: LaneGraphNode) -> float:
        pts = lane.centerline_xy
        if len(pts) < 2:
            return 1.0
        return sum(distance_2d(*pts[i - 1], *pts[i]) for i in range(1, len(pts)))

    def route_lane_sequence(
        self,
        start_lane_id: str,
        goal_lane_id: str,
        lane_change_penalty_m: float = 12.0,
        blocked_lane_ids: Optional[set[str]] = None,
    ) -> List[str]:
        """Dijkstra 搜索从起点车道到终点车道的合法最低代价车道序列。"""
        blocked = blocked_lane_ids or set()
        if start_lane_id not in self.lanes or goal_lane_id not in self.lanes:
            raise KeyError("起点或终点车道 ID 不在当前车道图中")
        if start_lane_id == goal_lane_id:
            return [start_lane_id]

        dist: Dict[str, float] = {start_lane_id: 0.0}
        prev: Dict[str, str] = {}
        pq: List[Tuple[float, str]] = [(0.0, start_lane_id)]

        while pq:
            cur_cost, cur_id = heapq.heappop(pq)
            if cur_cost > dist.get(cur_id, float("inf")):
                continue
            if cur_id == goal_lane_id:
                break

            node = self.lanes[cur_id]
            neighbors: List[Tuple[str, float]] = []
            for nxt in node.successor_lane_ids:
                if nxt in self.lanes and nxt not in blocked:
                    neighbors.append((nxt, self._lane_length(self.lanes[nxt])))
            if node.left_lane_id and node.left_crossable and node.left_lane_id in self.lanes:
                if node.left_lane_id not in blocked:
                    neighbors.append((node.left_lane_id, lane_change_penalty_m))
            if node.right_lane_id and node.right_crossable and node.right_lane_id in self.lanes:
                if node.right_lane_id not in blocked:
                    neighbors.append((node.right_lane_id, lane_change_penalty_m))

            for nxt_id, step_cost in neighbors:
                cand = cur_cost + step_cost
                if cand < dist.get(nxt_id, float("inf")):
                    dist[nxt_id] = cand
                    prev[nxt_id] = cur_id
                    heapq.heappush(pq, (cand, nxt_id))

        if goal_lane_id not in prev:
            return []

        seq: List[str] = [goal_lane_id]
        while seq[-1] != start_lane_id:
            seq.append(prev[seq[-1]])
        seq.reverse()
        return seq


def generate_smooth_lane_change(
    start_x: float,
    start_y: float,
    heading_rad: float,
    lateral_shift_m: float,
    longitudinal_dist_m: float = 24.0,
    tail_straight_m: float = 12.0,
    step_m: float = 0.5,
) -> List[Waypoint2D]:
    """使用五次多项式最小冲击曲线 (Minimum-Jerk Quintic) 生成平滑变道轨迹。

    参数说明：
    - lateral_shift_m > 0 表示向车身左侧变道（如左侧超车），< 0 表示向右变道；
    - 五次多项式满足起终点横向位移、一阶导(航向角)、二阶导(曲率)全部连续为 0，
      极大降低急变道引发的压线和 |a| > 5m/s² 风险。
    """
    L = max(8.0, longitudinal_dist_m)
    c = math.cos(heading_rad)
    s = math.sin(heading_rad)

    pts: List[Tuple[float, float]] = []
    n_lc = max(10, int(math.ceil(L / step_m)))
    for i in range(n_lc + 1):
        tau = i / n_lc
        # 五次多项式 s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5
        blend = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
        lx = tau * L
        ly = lateral_shift_m * blend
        wx = start_x + lx * c - ly * s
        wy = start_y + lx * s + ly * c
        pts.append((wx, wy))

    # 追加变道后直线稳定段
    n_tail = max(1, int(math.ceil(max(0.0, tail_straight_m) / step_m)))
    for i in range(1, n_tail + 1):
        lx = L + i * step_m
        ly = lateral_shift_m
        wx = start_x + lx * c - ly * s
        wy = start_y + lx * s + ly * c
        pts.append((wx, wy))

    return resample_polyline(pts, step_m=step_m)
