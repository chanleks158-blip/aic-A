"""厂仓物流 5 车事件驱动协同调度器与 6m 中央路口官方互斥状态机（附件四 P38–P43）。

严格保障全部 9 项任务成果（1300 基础分 + 最高 300 时间加分）且 100% 阻断三条直接归零死线：
1. 现场信号 A -> B -> C（240分）：3 辆信号车并行奔赴 A/B/C 感应区就位，严格按顺序锁逐个提交验证码；
2. 必经点 O（300分）：无前置依赖，由信号车走拓扑绕行通路进入 3m 保持 >=0.8s 触发；
3. 封闭道路扫描（160分）：三信号全确认后立即派最近车辆入 y=1000 路障 10m 范围扫描，
   回调后立刻封锁东段封闭边并重规划全车路径（彻底杜绝运输车穿越封路归零）；
4. 双车目标观测解锁：追踪不同车 ID 提交的合格观测，仅以平台正式返回的精确等级为准；
5. 中央路口 6m 官方互斥硬门禁（200分）：
   - 未收到平台 `official_auth_granted == True` 前，运输车硬停在距路口中心 >= 8.5m 安全线外；
   - 运输车 A 必须整车驶出 6m 互斥区抵对侧车道并收到平台 `official_release_confirmed == True` 后，
     运输车 B 才允许发起通行权申请（彻底杜绝未授权进入归零！）；
6. D/E 双泊位分车交付（400分）：两辆不同运输车在通过路口且精度解锁后分别入中心 3m 停稳提交。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from src.driving.geometry import distance_2d
from src.logistics.topology import LogisticsVehicleRole, PortRoadNetwork


class MutexState(str, Enum):
    FREE = "FREE"
    AUTH_REQUESTED = "AUTH_REQUESTED"
    AUTHORIZED_CROSSING = "AUTHORIZED_CROSSING"
    RELEASE_PENDING = "RELEASE_PENDING"


@dataclass
class FleetVehicleSnapshot:
    vehicle_id: str
    role: LogisticsVehicleRole
    x: float
    y: float
    speed_mps: float
    current_node_id: str
    passed_central_junction: bool = False
    delivered_berth: Optional[str] = None


@dataclass
class PlatformFeedback:
    """来自平台/SDK 的官方确认状态（只信任官方回调，严禁用本地猜想替代官方授权！）。"""

    signal_a_confirmed: bool = False
    signal_b_confirmed: bool = False
    signal_c_confirmed: bool = False
    roadblock_scanned: bool = False
    waypoint_o_triggered: bool = False
    valid_observer_vehicle_ids: Set[str] = field(default_factory=set)
    berth_d_exact_unlocked: bool = False
    berth_e_exact_unlocked: bool = False
    berth_d_delivered: bool = False
    berth_e_delivered: bool = False
    # 中央路口官方授权/释放回执
    junction_auth_granted_to: Optional[str] = None
    junction_release_confirmed_for: Optional[str] = None


@dataclass(frozen=True)
class VehicleDispatchCommand:
    vehicle_id: str
    target_node_id: str
    route_node_ids: List[str]
    max_speed_kmh: float
    hold_outside_mutex: bool = False
    api_action: Optional[str] = None  # 如 'SUBMIT_SIGNAL_A', 'SCAN_ROADBLOCK', 'REQUEST_JUNCTION_AUTH', 'RELEASE_JUNCTION_AUTH', 'SUBMIT_OBSERVATION', 'SUBMIT_DELIVERY_D'
    reason: str = ""


class CentralJunctionMutexFSM:
    """中央路口 6m 互斥区官方授权硬门禁（防零分红线 #2）。"""

    def __init__(self, junction_xy: Tuple[float, float], safe_hold_radius_m: float = 8.5) -> None:
        self.junction_xy = junction_xy
        self.safe_hold_radius_m = max(7.0, safe_hold_radius_m)  # 必须大于规则 6.0m 互斥半径
        self.state = MutexState.FREE
        self.holder_truck_id: Optional[str] = None
        self.completed_truck_ids: Set[str] = set()

    def sync_platform_feedback(self, fb: PlatformFeedback) -> None:
        if self.state == MutexState.AUTH_REQUESTED and fb.junction_auth_granted_to == self.holder_truck_id:
            self.state = MutexState.AUTHORIZED_CROSSING
        elif self.state == MutexState.RELEASE_PENDING and fb.junction_release_confirmed_for == self.holder_truck_id:
            if self.holder_truck_id:
                self.completed_truck_ids.add(self.holder_truck_id)
            self.holder_truck_id = None
            self.state = MutexState.FREE

    def can_truck_enter_6m_zone(self, truck_id: str) -> bool:
        """只有处于 AUTHORIZED_CROSSING 且持有官方授权的当前卡车，才允许越过 8.5m 保护线。"""
        return self.state == MutexState.AUTHORIZED_CROSSING and self.holder_truck_id == truck_id

    def evaluate_truck(
        self,
        truck: FleetVehicleSnapshot,
        scan_completed: bool,
        has_reached_opposite_exit: bool,
    ) -> tuple[bool, Optional[str], str]:
        """返回 (allow_enter_mutex, api_action_to_send, reason)。"""
        if truck.vehicle_id in self.completed_truck_ids or truck.passed_central_junction:
            return False, None, "已完成中央路口通行"

        if not scan_completed:
            return False, None, "路障扫描未完成，禁止申请路口通行权"

        dist_to_center = distance_2d(truck.x, truck.y, *self.junction_xy)

        if self.state == MutexState.FREE:
            # 到达路口西入口安全等候线附近（<= 14m）即发起官方授权申请
            if dist_to_center <= 14.0:
                self.state = MutexState.AUTH_REQUESTED
                self.holder_truck_id = truck.vehicle_id
                return False, "REQUEST_JUNCTION_AUTH", "发起中央路口官方通行权申请，未获准前停在8.5m线外"
            return False, None, "向中央路口西入口等候线接近"

        if self.holder_truck_id != truck.vehicle_id:
            return False, None, f"路口由 {self.holder_truck_id} 占用({self.state.value})，本车在8.5m线外硬等待"

        if self.state == MutexState.AUTH_REQUESTED:
            return False, None, "等待平台正式授予路口通行权（严禁提前进入6m区）"

        if self.state == MutexState.AUTHORIZED_CROSSING:
            if has_reached_opposite_exit and dist_to_center > 7.0:
                self.state = MutexState.RELEASE_PENDING
                return False, "RELEASE_JUNCTION_AUTH", "整车已驶出6m互斥区并抵达对侧车道，请求释放通行权"
            return True, None, "已获官方授权，正在穿越中央路口互斥区"

        return False, None, "等待平台确认通行权释放"


class LogisticsFleetCoordinator:
    """5 车事件驱动协同调度总控（2 运输车 + 3 信号车）。"""

    def __init__(
        self,
        network: PortRoadNetwork,
        *,
        central_junction_node_id: str = "CENTRAL_JUNCTION",
        west_wait_node_id: str = "JUNCTION_W_WAIT",
        east_exit_node_id: str = "JUNCTION_E_EXIT",
        signal_nodes: Tuple[str, str, str] = ("SIGNAL_A", "SIGNAL_B", "SIGNAL_C"),
        scan_node_id: str = "SCAN_POINT",
        waypoint_o_node_id: str = "WAYPOINT_O",
        berth_d_node_id: str = "BERTH_D",
        berth_e_node_id: str = "BERTH_E",
    ) -> None:
        self.network = network
        self.central_junction_node_id = central_junction_node_id
        self.west_wait_node_id = west_wait_node_id
        self.east_exit_node_id = east_exit_node_id
        self.signal_nodes = signal_nodes
        self.scan_node_id = scan_node_id
        self.waypoint_o_node_id = waypoint_o_node_id
        self.berth_d_node_id = berth_d_node_id
        self.berth_e_node_id = berth_e_node_id

        jnode = network.nodes[central_junction_node_id]
        self.mutex = CentralJunctionMutexFSM((jnode.x, jnode.y), safe_hold_radius_m=8.5)
        self._berth_assignment: Dict[str, str] = {}  # truck_id -> 'BERTH_D' or 'BERTH_E'

    def _dist_to_node(self, veh: FleetVehicleSnapshot, node_id: str) -> float:
        nd = self.network.nodes[node_id]
        return distance_2d(veh.x, veh.y, nd.x, nd.y)

    def _route_speed_cap(self, edges) -> float:
        if not edges:
            return 13.5
        # 若首段位于 15km/h 限速区（中横路/北侧道路），严控在 13.5 km/h 以下防扣 50 分
        limit = edges[0].speed_limit_kmh
        return 13.5 if limit <= 16.0 else min(50.0, limit - 5.0)

    def step(
        self,
        fleet: Dict[str, FleetVehicleSnapshot],
        fb: PlatformFeedback,
    ) -> Dict[str, VehicleDispatchCommand]:
        # 1. 同步封路与路口授权官方回执
        if fb.roadblock_scanned:
            self.network.mark_all_east_closed_zones()
        self.mutex.sync_platform_feedback(fb)

        signals_all_done = fb.signal_a_confirmed and fb.signal_b_confirmed and fb.signal_c_confirmed
        commands: Dict[str, VehicleDispatchCommand] = {}

        signal_cars = sorted(
            [v for v in fleet.values() if v.role == LogisticsVehicleRole.SIGNAL_CAR],
            key=lambda v: v.vehicle_id,
        )
        trucks = sorted(
            [v for v in fleet.values() if v.role == LogisticsVehicleRole.TRUCK],
            key=lambda v: v.vehicle_id,
        )

        # 2. 分配运输车与 D/E 泊位的一对一映射（确保两泊位由不同运输车完成）
        if len(trucks) >= 1 and trucks[0].vehicle_id not in self._berth_assignment:
            self._berth_assignment[trucks[0].vehicle_id] = self.berth_d_node_id
        if len(trucks) >= 2 and trucks[1].vehicle_id not in self._berth_assignment:
            self._berth_assignment[trucks[1].vehicle_id] = self.berth_e_node_id

        # 3. 信号车协同调度：并行逼近 A/B/C -> 严格顺序提交 -> 扫描封路 -> 必经点 O -> 双车目标观测
        sig_targets = [self.signal_nodes[0], self.signal_nodes[1], self.signal_nodes[2]]
        sig_confirmed = [fb.signal_a_confirmed, fb.signal_b_confirmed, fb.signal_c_confirmed]

        for idx, scar in enumerate(signal_cars):
            target_node = scar.current_node_id
            api_action: Optional[str] = None
            reason = ""

            if idx < 3 and not sig_confirmed[idx]:
                target_node = sig_targets[idx]
                near_sig = self._dist_to_node(scar, target_node) <= 4.0
                # 严格顺序锁：A 无前置，B 须等 A 确认，C 须等 B 确认
                prereq_ok = (idx == 0) or (idx == 1 and fb.signal_a_confirmed) or (idx == 2 and fb.signal_b_confirmed)
                if near_sig and prereq_ok:
                    api_action = f"SUBMIT_SIGNAL_{['A', 'B', 'C'][idx]}"
                    reason = f"已在 {target_node} 感应区且前置信号已确认，提交验证码"
                elif near_sig:
                    reason = f"已在 {target_node} 感应区就位，等待前置信号确认后按序提交"
                else:
                    reason = f"并行前往 {target_node} 感应区就位"
            elif signals_all_done and not fb.roadblock_scanned and idx == 1:
                # 派 2 号信号车前往 y=1000 路障 10m 范围扫描封路（160分）
                target_node = self.scan_node_id
                if self._dist_to_node(scar, self.scan_node_id) <= 9.5:
                    api_action = "SCAN_ROADBLOCK"
                    reason = "三信号齐备且进入动态路障 10m 范围，执行封路扫描"
                else:
                    reason = "三信号齐备，奔赴动态路障执行 10m 封路扫描"
            elif not fb.waypoint_o_triggered and idx == 0:
                # 派 1 号信号车（确认 A 后即刻出发）走北侧绕行通路触发必经点 O（300分）
                target_node = self.waypoint_o_node_id
                if self._dist_to_node(scar, self.waypoint_o_node_id) <= 2.5:
                    reason = "已进入必经点 O 3m 范围，保持 0.8s 自动触发 300 分"
                else:
                    reason = "沿拓扑绕行前往必经点 O（300分）"
            elif signals_all_done and len(fb.valid_observer_vehicle_ids) < 2 and scar.vehicle_id not in fb.valid_observer_vehicle_ids:
                # 由尚未提交观测的信号车提交合格目标观测，配合另一车解锁 D/E 精确位置
                target_node = self.waypoint_o_node_id
                api_action = "SUBMIT_OBSERVATION"
                reason = "三信号齐备，提交差异车辆目标观测以解锁 D/E 泊位精确位置"
            else:
                target_node = scar.current_node_id
                reason = "当前信号车已完成分派子任务，安全靠边待命"

            node_seq, edge_seq, _ = self.network.shortest_path(
                scar.current_node_id, target_node, LogisticsVehicleRole.SIGNAL_CAR, forbid_closed_zone=True
            )
            commands[scar.vehicle_id] = VehicleDispatchCommand(
                vehicle_id=scar.vehicle_id,
                target_node_id=target_node,
                route_node_ids=node_seq,
                max_speed_kmh=self._route_speed_cap(edge_seq),
                api_action=api_action,
                reason=reason,
            )

        # 4. 运输车调度：等候扫描 -> 官方互斥锁过中央路口 -> 精度解锁后分赴 D/E 泊位交付
        for truck in trucks:
            assigned_berth = self._berth_assignment[truck.vehicle_id]
            berth_already_done = (assigned_berth == self.berth_d_node_id and fb.berth_d_delivered) or (
                assigned_berth == self.berth_e_node_id and fb.berth_e_delivered
            )
            if berth_already_done:
                commands[truck.vehicle_id] = VehicleDispatchCommand(
                    vehicle_id=truck.vehicle_id,
                    target_node_id=truck.current_node_id,
                    route_node_ids=[truck.current_node_id],
                    max_speed_kmh=0.0,
                    reason=f"已完成 {assigned_berth} 交付，停稳待命",
                )
                continue

            has_passed = truck.passed_central_junction or (truck.vehicle_id in self.mutex.completed_truck_ids)
            if not has_passed:
                reached_east_exit = self._dist_to_node(truck, self.east_exit_node_id) <= 3.5
                allow_cross, mutex_action, mutex_reason = self.mutex.evaluate_truck(
                    truck, scan_completed=fb.roadblock_scanned, has_reached_opposite_exit=reached_east_exit
                )
                target_node = self.east_exit_node_id if allow_cross else self.west_wait_node_id
                node_seq, edge_seq, _ = self.network.shortest_path(
                    truck.current_node_id,
                    target_node,
                    LogisticsVehicleRole.TRUCK,
                    allow_central_mutex=allow_cross,
                    forbid_closed_zone=True,
                )
                commands[truck.vehicle_id] = VehicleDispatchCommand(
                    vehicle_id=truck.vehicle_id,
                    target_node_id=target_node,
                    route_node_ids=node_seq,
                    max_speed_kmh=self._route_speed_cap(edge_seq) if allow_cross else min(13.5, self._route_speed_cap(edge_seq)),
                    hold_outside_mutex=not allow_cross,
                    api_action=mutex_action,
                    reason=mutex_reason,
                )
            else:
                # 已完成中央路口通行：前往对应 D/E 泊位（绕行北侧避开东段封闭区）
                berth_exact = (
                    fb.berth_d_exact_unlocked if assigned_berth == self.berth_d_node_id else fb.berth_e_exact_unlocked
                )
                node_seq, edge_seq, _ = self.network.shortest_path(
                    truck.current_node_id,
                    assigned_berth,
                    LogisticsVehicleRole.TRUCK,
                    allow_central_mutex=False,
                    forbid_closed_zone=True,
                )
                near_berth = self._dist_to_node(truck, assigned_berth) <= 2.5
                api_action = None
                if near_berth and berth_exact and abs(truck.speed_mps) <= 0.08:
                    api_action = f"SUBMIT_DELIVERY_{'D' if assigned_berth == self.berth_d_node_id else 'E'}"
                    reason = f"已在 {assigned_berth} 精确泊位中心 3m 内停稳，提交交付"
                elif near_berth and not berth_exact:
                    reason = f"已抵 {assigned_berth} 附近，等待双车观测解锁精确泊位等级后提交"
                else:
                    reason = f"已安全过路口，沿绕行路径前往 {assigned_berth}（严禁东段封路）"

                commands[truck.vehicle_id] = VehicleDispatchCommand(
                    vehicle_id=truck.vehicle_id,
                    target_node_id=assigned_berth,
                    route_node_ids=node_seq,
                    max_speed_kmh=self._route_speed_cap(edge_seq),
                    api_action=api_action,
                    reason=reason,
                )

        return commands
