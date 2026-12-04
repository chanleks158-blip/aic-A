"""厂仓物流路网有向拓扑、封路动态切除与 15km/h 限速区/3.17m 窄口属性管理。

依据附件四 P39–P40：
- 7 条主干道路拓扑（上横路、中横路[15km/h]、北侧东西向道路[15km/h]、西侧南北路、
  中央宽通道含环岛、能源区东侧南北路、临港南北路）；
- 东段封闭区（2980~3820）在完成扫描或静态预知后必须对运输车彻底封边，严防穿越归零；
- 标注 17 处静态障碍窄口最小净宽（最低 3.17m），自动为卡车（宽 2.5m）触发 Stanley 精准对中模式；
- 拿到官方 `tracks/港口测试赛道-本科组-进阶版.json` 后可通过节点/边加载器直接替换坐标。
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple


class LogisticsVehicleRole(str, Enum):
    TRUCK = "TRUCK"            # 运输车（卡车，宽 2.5m，承担中央路口通行与 D/E 泊位交付）
    SIGNAL_CAR = "SIGNAL_CAR"  # 信号车（轿车，承担 A/B/C 信号、扫描、观测、必经点 O）


@dataclass(frozen=True)
class PortNode:
    node_id: str
    x: float
    y: float
    tag: str = ""  # 如 'SIGNAL_A', 'SIGNAL_B', 'SIGNAL_C', 'SCAN_ZONE', 'CENTRAL_JUNCTION', 'WAYPOINT_O', 'BERTH_D', 'BERTH_E'


@dataclass
class PortEdge:
    edge_id: str
    u: str
    v: str
    length_m: float
    road_name: str
    speed_limit_kmh: float = 60.0       # 中横路与北侧东西向道路为 15.0 km/h
    min_clear_width_m: float = 7.0      # < 3.6m 时对卡车标记为窄口精准控车段
    is_closed_east_zone: bool = False   # 东段 2980~3820 封路标记（运输车绝对禁入！）
    is_central_mutex: bool = False      # 中央路口 6m 互斥控制区
    bidirectional: bool = True


class PortRoadNetwork:
    """支持封路动态重构与车辆角色权限隔离的厂仓路网路由器。"""

    def __init__(self, nodes: Sequence[PortNode], edges: Sequence[PortEdge]) -> None:
        self.nodes: Dict[str, PortNode] = {n.node_id: n for n in nodes}
        self.edges: Dict[str, PortEdge] = {e.edge_id: e for e in edges}
        self.vehicle_widths: Dict[LogisticsVehicleRole, float] = {}
        self.closed_edge_ids: Set[str] = {e.edge_id for e in edges if e.is_closed_east_zone}

    def mark_edge_closed(self, edge_id: str) -> None:
        if edge_id in self.edges:
            self.edges[edge_id].is_closed_east_zone = True
            self.closed_edge_ids.add(edge_id)

    def mark_all_east_closed_zones(self) -> List[str]:
        """路障扫描后激活所有标记为东段封闭区的边封锁。"""
        affected: List[str] = []
        for eid, edge in self.edges.items():
            if edge.is_closed_east_zone or "closed" in eid.lower() or "east_fence" in eid.lower():
                edge.is_closed_east_zone = True
                self.closed_edge_ids.add(eid)
                affected.append(eid)
        return affected

    def _adjacency(self) -> Dict[str, List[Tuple[str, PortEdge]]]:
        adj: Dict[str, List[Tuple[str, PortEdge]]] = {nid: [] for nid in self.nodes}
        for edge in self.edges.values():
            if edge.u in adj and edge.v in adj:
                adj[edge.u].append((edge.v, edge))
                if edge.bidirectional:
                    adj[edge.v].append((edge.u, edge))
        return adj

    def shortest_path(
        self,
        start_node_id: str,
        goal_node_id: str,
        role: LogisticsVehicleRole,
        *,
        allow_central_mutex: bool = False,
        forbid_closed_zone: bool = True,
    ) -> tuple[List[str], List[PortEdge], float]:
        """按预计通行时间搜索最优合规路径，硬隔离封闭区与未授权中央路口。"""
        if start_node_id not in self.nodes or goal_node_id not in self.nodes:
            raise KeyError("起终点节点不在路网中")
        if start_node_id == goal_node_id:
            return [start_node_id], [], 0.0

        adj = self._adjacency()
        dist: Dict[str, float] = {start_node_id: 0.0}
        prev: Dict[str, Tuple[str, PortEdge]] = {}
        pq: List[Tuple[float, str]] = [(0.0, start_node_id)]

        while pq:
            cost_s, cur = heapq.heappop(pq)
            if cost_s > dist.get(cur, float("inf")):
                continue
            if cur == goal_node_id:
                break

            for nxt, edge in adj[cur]:
                if edge.min_clear_width_m < self.vehicle_widths.get(role, 0.0):
                    continue
                # 零分防线 1：严禁穿越封闭道路（无论何种情况运输车绝不走封闭边）
                if (forbid_closed_zone or role == LogisticsVehicleRole.TRUCK) and edge.is_closed_east_zone:
                    continue
                # 零分防线 2：未获官方授权严禁将运输车规划穿过中央路口 6m 互斥区
                if edge.is_central_mutex and role == LogisticsVehicleRole.TRUCK and not allow_central_mutex:
                    continue

                # 按安全限速估算通行耗时，窄口段附加小额审慎权重
                guard_v_mps = max(2.0, (edge.speed_limit_kmh - 1.5) / 3.6)
                narrow_penalty_s = 3.0 if (role == LogisticsVehicleRole.TRUCK and edge.min_clear_width_m < 3.6) else 0.0
                # 车辆扫掠外廓逼近固定障碍时优先选择有余量的相邻道路。
                # 车辆进入弯折窄口时前后角扫过的范围大于静态车宽。
                # 同样可达时偏好较宽通道；必要时仍可从正式窄口低速通过。
                preferred_width = 5.1 if role == LogisticsVehicleRole.TRUCK else 4.5
                clearance_cost = max(0.0, preferred_width-edge.min_clear_width_m)*edge.length_m*1.0
                step_time_s = edge.length_m / guard_v_mps + narrow_penalty_s + clearance_cost

                cand = cost_s + step_time_s
                if cand < dist.get(nxt, float("inf")):
                    dist[nxt] = cand
                    prev[nxt] = (cur, edge)
                    heapq.heappush(pq, (cand, nxt))

        if goal_node_id not in prev:
            return [], [], float("inf")

        node_seq: List[str] = [goal_node_id]
        edge_seq: List[PortEdge] = []
        while node_seq[-1] != start_node_id:
            p_node, p_edge = prev[node_seq[-1]]
            node_seq.append(p_node)
            edge_seq.append(p_edge)
        node_seq.reverse()
        edge_seq.reverse()
        return node_seq, edge_seq, dist[goal_node_id]


def build_reference_port_topology() -> PortRoadNetwork:
    """构建对齐附件四 P39 逻辑结构的离线抽象港口路网（仅用于无赛道JSON阶段单元测试）。

    拿到真实 `港口测试赛道-本科组-进阶版.json` 后，应直接用真实解析坐标替换本函数。
    """
    nodes = [
        PortNode("WEST_NORTH", 0.0, 200.0),
        PortNode("WEST_MID", 0.0, 100.0),
        PortNode("WEST_SOUTH", 0.0, 0.0),
        PortNode("SIGNAL_A", 60.0, 0.0, tag="SIGNAL_A"),
        PortNode("ROUNDABOUT", 120.0, 100.0, tag="ROUNDABOUT"),
        PortNode("JUNCTION_W_WAIT", 111.0, 100.0, tag="JUNCTION_W_WAIT"),
        PortNode("CENTRAL_JUNCTION", 120.0, 100.0, tag="CENTRAL_JUNCTION"),
        PortNode("JUNCTION_E_EXIT", 129.0, 100.0, tag="JUNCTION_E_EXIT"),
        PortNode("NORTH_AXIS", 120.0, 200.0),
        PortNode("SOUTH_AXIS", 120.0, 0.0),
        PortNode("SIGNAL_B", 180.0, 0.0, tag="SIGNAL_B"),
        PortNode("SCAN_POINT", 210.0, 100.0, tag="SCAN_ZONE"),
        PortNode("SIGNAL_C", 220.0, 200.0, tag="SIGNAL_C"),
        PortNode("WAYPOINT_O", 260.0, 200.0, tag="WAYPOINT_O"),  # 绕行北侧通往必经点 O
        PortNode("EAST_MID", 300.0, 100.0),
        PortNode("BERTH_D", 340.0, 100.0, tag="BERTH_D"),
        PortNode("BERTH_E", 340.0, 200.0, tag="BERTH_E"),
    ]
    edges = [
        # 西侧南北向道路
        PortEdge("e_west_ns1", "WEST_SOUTH", "WEST_MID", 100.0, "西侧南北向道路", 60.0, 7.0),
        PortEdge("e_west_ns2", "WEST_MID", "WEST_NORTH", 100.0, "西侧南北向道路", 60.0, 7.0),
        # 上横路（含窄口 ob_h0_mid / ob_h0_gate 净宽 3.17m）
        PortEdge("e_h0_1", "WEST_SOUTH", "SIGNAL_A", 60.0, "上横路", 60.0, 3.17),
        PortEdge("e_h0_2", "SIGNAL_A", "SOUTH_AXIS", 60.0, "上横路", 60.0, 4.17),
        PortEdge("e_h0_3", "SOUTH_AXIS", "SIGNAL_B", 60.0, "上横路", 60.0, 3.17),
        # 中央宽通道
        PortEdge("e_axis_s", "SOUTH_AXIS", "JUNCTION_W_WAIT", 100.0, "中央宽通道", 60.0, 6.0),
        PortEdge("e_axis_n", "JUNCTION_E_EXIT", "NORTH_AXIS", 100.0, "中央宽通道", 60.0, 3.17),
        # 中横路（15km/h 限速区 + 中央路口 6m 互斥区 + 东段封闭区）
        PortEdge("e_mid_w", "WEST_MID", "JUNCTION_W_WAIT", 111.0, "中横路", 15.0, 3.33),
        PortEdge("e_central_mutex_in", "JUNCTION_W_WAIT", "CENTRAL_JUNCTION", 9.0, "中横路", 15.0, 3.33, is_central_mutex=True),
        PortEdge("e_central_mutex_out", "CENTRAL_JUNCTION", "JUNCTION_E_EXIT", 9.0, "中横路", 15.0, 3.33, is_central_mutex=True),
        PortEdge("e_mid_to_scan", "JUNCTION_E_EXIT", "SCAN_POINT", 81.0, "中横路", 15.0, 4.08),
        # 东段封闭围挡段（2980~3820）：初始未知时允许扫描前不规划穿过，扫描后硬封锁
        PortEdge("e_east_closed_fence", "SCAN_POINT", "EAST_MID", 90.0, "中横路东段封闭区", 15.0, 0.0, is_closed_east_zone=True),
        PortEdge("e_mid_berth_d", "EAST_MID", "BERTH_D", 40.0, "中横路", 15.0, 4.08),
        # 北侧东西向道路（15km/h 限速区，拓扑绕行通往必经点 O 与 E 泊位）
        PortEdge("e_north_w", "WEST_NORTH", "NORTH_AXIS", 120.0, "北侧东西向道路", 15.0, 3.33),
        PortEdge("e_north_c", "NORTH_AXIS", "SIGNAL_C", 100.0, "北侧东西向道路", 15.0, 3.33),
        PortEdge("e_north_o", "SIGNAL_C", "WAYPOINT_O", 40.0, "北侧东西向道路", 15.0, 3.33),
        PortEdge("e_north_e", "WAYPOINT_O", "BERTH_E", 80.0, "北侧东西向道路", 15.0, 4.08),
        # 能源区东侧/临港南北向道路（绕过东段封路连接北侧 O 点至东侧中横路 D 泊位）
        PortEdge("e_east_bypass_1", "WAYPOINT_O", "EAST_MID", 108.0, "能源区东侧南北向道路", 60.0, 4.67),
        PortEdge("e_east_bypass_2", "SIGNAL_B", "SCAN_POINT", 104.0, "能源区东侧南北向道路", 60.0, 4.67),
    ]
    return PortRoadNetwork(nodes, edges)
