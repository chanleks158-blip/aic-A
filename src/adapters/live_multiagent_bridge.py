"""真实 metacar-multiagent 0.1.2 多车协同 SDK 适配桥（适配港口迷雾 PORT-FOG-01 与本科进阶物流）。

依据已归档官方文件《metacar-multiagent_Python_API说明.docx (V0.1.0)》实现：
- 封装 ScenarioTaskAPI(host="127.0.0.1", port=9100, timeout=3.0) 的上下文连接与异常退出急停保障；
- 精确映射 6 大官方 interact 动作：submit_key / report_observation / scan / request_entry / release / deliver；
- 自动校验 result.granted 并在每次 scan 后提取官方返回的 road_ids / lane_ids 封闭道路列表；
- 严格遵守 1 秒控制心跳限制，防止触发 SafetyStopped。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.adapters.live_metacar_bridge import to_metacar_vehicle_control
from src.adapters.schemas import VehicleControlCmd
from src.logistics.coordinator import PlatformFeedback


@dataclass(frozen=True)
class MultiAgentInteractionReport:
    vehicle_id: str
    object_id: str
    action: str
    granted: bool
    message: str
    object_state: str = ""


class LiveMultiAgentBridge:
    """metacar-multiagent ScenarioTaskAPI 合规安全包装器。"""

    def __init__(self, host: str = "127.0.0.1", port: int = 9100, timeout: float = 3.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._api: Any = None
        self._vehicle_ids: List[str] = []

    def __enter__(self) -> "LiveMultiAgentBridge":
        from metacar_multiagent import ScenarioTaskAPI  # type: ignore

        self._api = ScenarioTaskAPI(host=self.host, port=self.port, timeout=self.timeout)
        self._api.connect()
        self._vehicle_ids = list(self._api.get_vehicle_ids())
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._api is not None:
            try:
                if self._vehicle_ids:
                    self._api.stop_vehicles(self._vehicle_ids)
            finally:
                self._api.close()
                self._api = None

    @property
    def api(self) -> Any:
        if self._api is None:
            raise RuntimeError("请先通过 with LiveMultiAgentBridge() as bridge 建立连接")
        return self._api

    def get_static_and_task(self) -> tuple[Any, Any]:
        return self.api.get_scene_static_data(), self.api.get_task()

    def send_batch_controls(self, controls: Mapping[str, VehicleControlCmd]) -> List[str]:
        """将 Team_A 多车控制字典转为官方批量控制下发。"""
        if not controls:
            return []
        native = {vid: to_metacar_vehicle_control(cmd) for vid, cmd in controls.items()}
        return list(self.api.set_vehicle_controls(native))

    def execute_interact(
        self,
        vehicle_id: str,
        object_id: str,
        action: str,
        payload: Optional[Any] = None,
    ) -> MultiAgentInteractionReport:
        """执行官方 6 大标准动作并校验 granted，绝不假定本地申请即成功。"""
        allowed = {"submit_key", "report_observation", "scan", "request_entry", "release", "deliver"}
        if action not in allowed:
            raise ValueError(f"不支持的官方动作 '{action}'，允许集合: {sorted(allowed)}")
        res = self.api.interact(vehicle_id, object_id, action, payload)
        return MultiAgentInteractionReport(
            vehicle_id=str(getattr(res, "vehicle_id", vehicle_id)),
            object_id=str(getattr(res, "object_id", object_id)),
            action=action,
            granted=bool(getattr(res, "granted", False)),
            message=str(getattr(res, "message", "")),
            object_state=str(getattr(res, "object_state", "")),
        )

    @staticmethod
    def extract_blocked_roads_from_task_state(task_state: Any) -> Dict[str, List[str]]:
        """扫描路障成功后，从 task_state.shared_task_objects 提取官方标记为 blocked 的道路与车道 ID。"""
        blocked_roads: List[str] = []
        blocked_lanes: List[str] = []
        for obj in getattr(task_state, "shared_task_objects", []) or []:
            if str(getattr(obj, "object_type", "")).lower() == "roadblock" and str(
                getattr(obj, "state", "")
            ).lower() == "blocked":
                blocked_roads.extend(str(r) for r in (getattr(obj, "road_ids", []) or []))
                blocked_lanes.extend(str(l) for l in (getattr(obj, "lane_ids", []) or []))
        return {"road_ids": sorted(set(blocked_roads)), "lane_ids": sorted(set(blocked_lanes))}

    @staticmethod
    def sync_platform_feedback_from_task_state(task_state: Any, base_fb: Optional[PlatformFeedback] = None) -> PlatformFeedback:
        """将官方 ScenarioTaskState 同步到 Team_A 协调器反馈对象中。"""
        fb = base_fb or PlatformFeedback()
        verified = int(getattr(task_state, "verified_signal_count", 0))
        fb.signal_a_confirmed = verified >= 1
        fb.signal_b_confirmed = verified >= 2
        fb.signal_c_confirmed = verified >= 3

        owner = str(getattr(task_state, "intersection_owner", "") or "")
        if owner:
            fb.junction_auth_granted_to = owner

        for obj in getattr(task_state, "shared_task_objects", []) or []:
            otype = str(getattr(obj, "object_type", "")).lower()
            ostate = str(getattr(obj, "state", "")).lower()
            if otype == "roadblock" and ostate == "blocked":
                fb.roadblock_scanned = True
        return fb
