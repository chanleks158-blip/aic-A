"""停车区违规检测与功能区合规审查判定引擎（附件三任务2 & 任务3）。

关键保分机制：
1. 停车区违规检测（P32–33, P35）：
   - 判定规则①：车身任一角点落入限制禁停区多边形 -> 违规；
   - 判定规则②：车身 4 个角点未完全落在同一个正常车位多边形内（含压线/越界）-> 违规；
2. 功能区合规审查（P33–35）：
   - 解析入口规则牌的正向白名单（“仅允许...停放”）与负向黑名单（“不得/禁止...停入”）；
   - 按规则 ID 分别聚合去重违规车号列表；
3. 跨帧置信度投票去重池（MultiFrameVoteAggregator）：
   - 针对规则边界 `A=0 且 B>0 -> SuccessRate=0`，要求同一车号连续或累计达到 `min_confirm_frames >= 3`
     且置信度达标才进入最终上报集合，杜绝单帧 OCR 噪点误报导致整题清零！
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.driving.geometry import point_in_convex_polygon, vehicle_obb_corners


Polygon2D = Sequence[Tuple[float, float]]


@dataclass(frozen=True)
class ObservedParkedVehicle:
    """巡检单帧观测到的静态车辆几何与视觉标识。"""

    vehicle_id: str
    center_x: float
    center_y: float
    yaw_rad: float
    length_m: float
    width_m: float
    ocr_confidence: float = 0.95
    sticker_color: str = "未知"     # 如 "蓝色" / "红色" / "绿色" / "黄色"
    vehicle_category: str = "小汽车" # 如 "小汽车" / "三轮车" / "卡车" / "摩托车"


@dataclass(frozen=True)
class ParkingViolationResult:
    vehicle_id: str
    is_violation: bool
    reason: str


def evaluate_parking_zone_violation(
    vehicle: ObservedParkedVehicle,
    normal_slot_polygons: Sequence[Polygon2D],
    forbidden_zone_polygons: Sequence[Polygon2D],
    shrink_margin_m: float = 0.0,
) -> ParkingViolationResult:
    """几何判定车辆是否占用禁停区或越界/压线未完全停入正常车位。"""
    eff_len = max(0.5, vehicle.length_m - 2.0 * shrink_margin_m)
    eff_wid = max(0.5, vehicle.width_m - 2.0 * shrink_margin_m)
    corners = vehicle_obb_corners(vehicle.center_x, vehicle.center_y, vehicle.yaw_rad, eff_len, eff_wid)
    sample_pts = list(corners) + [(vehicle.center_x, vehicle.center_y)]

    # 1. 占用限制停车区域（禁停区）：只要中心或任意角点落入禁停区即违规
    for z_idx, zone in enumerate(forbidden_zone_polygons):
        if any(point_in_convex_polygon(px, py, zone) for px, py in sample_pts):
            return ParkingViolationResult(
                vehicle_id=vehicle.vehicle_id,
                is_violation=True,
                reason=f"占用禁停区 #{z_idx}",
            )

    # 2. 正常车位检查：车身 4 个角点必须全部完全落在某同一个正常车位内部
    for slot in normal_slot_polygons:
        if all(point_in_convex_polygon(px, py, slot) for px, py in corners):
            return ParkingViolationResult(
                vehicle_id=vehicle.vehicle_id,
                is_violation=False,
                reason="规范停放于车位内部",
            )

    return ParkingViolationResult(
        vehicle_id=vehicle.vehicle_id,
        is_violation=True,
        reason="未完全停放在规定车位范围内（越界/压线）",
    )


class RulePolarity(str, Enum):
    ALLOW_ONLY = "ALLOW_ONLY"  # 仅允许特定特征车辆停放
    FORBID = "FORBID"          # 禁止/不得特定特征车辆停放


class RuleFeatureType(str, Enum):
    COLOR_STICKER = "COLOR_STICKER"
    VEHICLE_CATEGORY = "VEHICLE_CATEGORY"


@dataclass(frozen=True)
class FunctionalZoneRule:
    rule_id: str
    raw_text: str
    polarity: RulePolarity
    feature_type: RuleFeatureType
    target_values: frozenset[str]
    required_categories: frozenset[str] = frozenset()


_COLOR_KEYWORDS = ("蓝色", "红色", "绿色", "黄色", "白色", "黑色", "橙色", "紫色")
_CATEGORY_KEYWORDS = ("三轮车", "摩托车", "自行车", "电动车", "卡车", "货车", "公交车", "大巴", "小汽车", "轿车", "SUV")


def parse_functional_zone_rule(rule_id: str, rule_text: str) -> FunctionalZoneRule:
    """解析附件三 P33 功能区入口规则说明文本（支持肯定白名单与否定黑名单）。"""
    text = rule_text.strip()
    # 兼容仿真远距/反光牌面常见 OCR 形近错字，不改变真实规则语义。
    text = re.sub(r"不[充元免九光]许", "不允许", text)
    text = re.sub(r"仅[充元免九光]许", "仅允许", text)
    text = re.sub(r"小?[桥折辆]车", "小轿车", text)
    text = re.sub(r"[床泰楼期]止", "禁止", text)
    is_allow_only = any(kw in text for kw in ("仅允许", "只允许", "仅限", "只限", "限于"))
    is_forbid = any(kw in text for kw in ("不得", "禁止", "严禁", "不允许", "不可", "禁停"))

    # 若同时未显式命中，默认偏向保守解析
    polarity = RulePolarity.ALLOW_ONLY if (is_allow_only and not is_forbid) else RulePolarity.FORBID

    matched_colors = {c for c in _COLOR_KEYWORDS if c in text or c[0] + "色" in text}
    matched_cats = {k for k in _CATEGORY_KEYWORDS if k in text}

    if matched_colors:
        return FunctionalZoneRule(
            rule_id=rule_id,
            raw_text=text,
            polarity=polarity,
            feature_type=RuleFeatureType.COLOR_STICKER,
            target_values=frozenset(matched_colors),
            required_categories=frozenset(matched_cats),
        )
    if matched_cats:
        return FunctionalZoneRule(
            rule_id=rule_id,
            raw_text=text,
            polarity=polarity,
            feature_type=RuleFeatureType.VEHICLE_CATEGORY,
            target_values=frozenset(matched_cats),
        )
    raise ValueError(f"无法从功能区规则文本中解析出颜色标识或车型类别: '{rule_text}'")


def is_vehicle_violating_zone_rule(vehicle: ObservedParkedVehicle, rule: FunctionalZoneRule) -> bool:
    """按单一特征规则判定区域内车辆是否违规停放。"""
    if rule.feature_type == RuleFeatureType.COLOR_STICKER:
        actual = vehicle.sticker_color.strip()
    else:
        actual = vehicle.vehicle_category.strip()

    matched = actual in rule.target_values
    if rule.required_categories:
        category=vehicle.vehicle_category.strip()
        equivalent={"小汽车":"轿车","小轿车":"轿车","货车":"卡车","大巴":"公交车"}
        allowed={equivalent.get(value,value) for value in rule.required_categories}
        if category=="未知" and matched:
            return False
        matched=matched and equivalent.get(category,category) in allowed
    if rule.polarity == RulePolarity.ALLOW_ONLY:
        # 仅允许目标类别停放 -> 不匹配即违规（注意未知特征时不盲目误报，留待近距离复检）
        if actual == "未知":
            return False
        return not matched
    # 禁止目标类别停放 -> 匹配即违规
    return matched


class MultiFrameVoteDeduplicator:
    """跨帧投票与去重上报池（防止单帧 OCR 幻觉引发 A=0,B>0 零分灾难）。"""

    def __init__(self, min_confirm_frames: int = 3, min_avg_confidence: float = 0.70) -> None:
        self.min_confirm_frames = max(1, min_confirm_frames)
        self.min_avg_confidence = min_avg_confidence
        self._votes: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    def record(self, bucket_key: str, vehicle_id: str, confidence: float, is_violation: bool) -> None:
        vid = vehicle_id.strip().upper()
        if not vid:
            return
        if is_violation:
            self._votes[bucket_key][vid].append(confidence)

    def get_confirmed_ids(self, bucket_key: str) -> List[str]:
        confirmed: List[str] = []
        for vid, confs in self._votes.get(bucket_key, {}).items():
            if len(confs) >= self.min_confirm_frames:
                avg_conf = sum(confs) / len(confs)
                if avg_conf >= self.min_avg_confidence:
                    confirmed.append(vid)
        return sorted(set(confirmed))

    def export_all_buckets(self, expected_buckets: Optional[Iterable[str]] = None) -> Dict[str, List[str]]:
        keys = set(self._votes.keys())
        if expected_buckets is not None:
            keys.update(expected_buckets)
        return {k: self.get_confirmed_ids(k) for k in sorted(keys)}
