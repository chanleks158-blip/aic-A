"""逐题字段权限白名单过滤器（防误读裁判保留字段与隐藏真值）。

依据规则 PDF P1、P3 及任务书第 6 节：
- 每道题均列明允许读取的输入、必须返回的结果和裁判保留字段；
- 禁止读取裁判真值、隐藏答案、未解锁精确位置或评分器内部信息。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Set


# 默认拦截的高危裁判/真值特征词（一旦正式赛题包下发白名单，以正式逐题白名单精确覆盖）
DEFAULT_FORBIDDEN_FIELD_KEYWORDS: frozenset[str] = frozenset(
    {
        "referee",
        "judge",
        "ground_truth",
        "gt_",
        "hidden_",
        "secret_",
        "exact_berth_secret",
        "internal_score",
        "violation_answer",
    }
)


@dataclass(frozen=True)
class TaskFieldPolicy:
    """单道赛题允许读取的顶层与嵌套字段白名单策略。"""

    task_id: str
    allowed_top_fields: frozenset[str]
    forbidden_keywords: frozenset[str] = DEFAULT_FORBIDDEN_FIELD_KEYWORDS
    notes: str = field(default="")


class WhitelistPermissionError(PermissionError):
    """当尝试访问不在赛题白名单内或命中裁判保留字段时抛出。"""


class WhitelistGuard:
    """在数据进入学生算法前执行显式白名单投影，并记录被过滤字段用于合规审计。"""

    def __init__(self, policy: TaskFieldPolicy) -> None:
        self.policy = policy
        self.dropped_fields_log: Set[str] = set()

    def _contains_forbidden_keyword(self, key: str) -> bool:
        lowered = key.lower()
        return any(kw in lowered for kw in self.policy.forbidden_keywords)

    def filter_mapping(self, raw_data: Mapping[str, Any]) -> dict[str, Any]:
        """仅保留策略允许且不含裁判保留特征词的字段。"""
        sanitized: dict[str, Any] = {}
        for key, value in raw_data.items():
            if self._contains_forbidden_keyword(key) or key not in self.policy.allowed_top_fields:
                self.dropped_fields_log.add(key)
                continue
            if isinstance(value, Mapping):
                sanitized[key] = self._strip_nested_forbidden(value, prefix=key)
            else:
                sanitized[key] = value
        return sanitized

    def _strip_nested_forbidden(self, nested: Mapping[str, Any], prefix: str) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for k, v in nested.items():
            path = f"{prefix}.{k}"
            if self._contains_forbidden_keyword(k):
                self.dropped_fields_log.add(path)
                continue
            if isinstance(v, Mapping):
                cleaned[k] = self._strip_nested_forbidden(v, prefix=path)
            else:
                cleaned[k] = v
        return cleaned

    @staticmethod
    def resolve_camera_list(sensor_obj: Any, attr_name: str = "ego_rgb_cams") -> list[Any]:
        """兼容读取传感器相机列表（防御 PDF P46 CamaraInfo / 空列表等边界）。"""
        if sensor_obj is None:
            return []
        if isinstance(sensor_obj, Mapping):
            cams = sensor_obj.get(attr_name, [])
        else:
            cams = getattr(sensor_obj, attr_name, [])
        return list(cams) if cams is not None else []

    @staticmethod
    def is_parking_slot_obstacle(obs_type_value: Any) -> bool:
        """兼容 PDF P46 PAPKING_SLOT = 30 原始拼写与数值判断。"""
        try:
            return int(obs_type_value) == 30
        except (TypeError, ValueError):
            name = str(obs_type_value).upper()
            return name.endswith("PAPKING_SLOT") or name.endswith("PARKING_SLOT")
