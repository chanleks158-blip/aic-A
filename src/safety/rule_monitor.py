"""运动学与赛题红线诊断监控器（供学生测试调参与离线回放审计使用）。

注意：本模块仅根据公开竞赛规则提供阈值检查与告警统计，不包含替代学生决策的控制律。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class SafetyAuditReport:
    max_speed_kmh: float = 0.0
    max_abs_accel_mps2: float = 0.0
    overspeed_detected: bool = False
    accel_exceeded_5mps2: bool = False
    smooth_bonus_eligible: bool = True
    zero_score_triggers: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class RuleKinematicsMonitor:
    """按赛题板块规则审计速度、加速度及直接归零事件。"""

    def __init__(self, speed_limit_kmh: float = 60.0, max_abs_accel_mps2: float = 5.0) -> None:
        self.speed_limit_kmh = speed_limit_kmh
        self.max_abs_accel_mps2 = max_abs_accel_mps2

    def audit_speed_trace(self, speeds_mps: List[float], dt_s: float) -> SafetyAuditReport:
        if dt_s <= 0:
            raise ValueError("采样步长 dt_s 必须大于 0")
        report = SafetyAuditReport()
        if not speeds_mps:
            return report

        for i, v_mps in enumerate(speeds_mps):
            v_kmh = abs(v_mps) * 3.6
            if v_kmh > report.max_speed_kmh:
                report.max_speed_kmh = v_kmh
            if v_kmh > self.speed_limit_kmh:
                report.overspeed_detected = True

            if i > 0:
                accel = abs(speeds_mps[i] - speeds_mps[i - 1]) / dt_s
                if accel > report.max_abs_accel_mps2:
                    report.max_abs_accel_mps2 = accel
                if accel > self.max_abs_accel_mps2:
                    report.accel_exceeded_5mps2 = True
                    report.smooth_bonus_eligible = False

        if report.overspeed_detected:
            report.warnings.append(
                f"超速告警：峰值 {report.max_speed_kmh:.2f} km/h > 限速 {self.speed_limit_kmh:.1f} km/h"
            )
        if report.accel_exceeded_5mps2:
            report.warnings.append(
                f"加速度超限：峰值 {report.max_abs_accel_mps2:.2f} m/s^2 > {self.max_abs_accel_mps2:.1f} m/s^2"
            )
        return report

    @staticmethod
    def check_logistics_zero_triggers(
        *,
        truck_entered_closed_east_zone: bool = False,
        truck_entered_central_6m_without_auth: bool = False,
        out_of_map_over_1m_duration_s: float = 0.0,
    ) -> List[str]:
        """依据附件四 P42 第7节检查厂仓物流三条直接归零红线。"""
        triggers: List[str] = []
        if truck_entered_closed_east_zone:
            triggers.append("ZERO_SCORE: 运输车穿越东段封闭道路（或撞倒围挡通行）")
        if truck_entered_central_6m_without_auth:
            triggers.append("ZERO_SCORE: 运输车未取得官方通行权进入中央路口6m互斥区")
        if out_of_map_over_1m_duration_s >= 1.0:
            triggers.append("ZERO_SCORE: 车辆中心超出地图边界>1.0m且持续>=1.0s")
        return triggers
