"""50页官方规则公式离线复算器（附件一至附件四精确对齐）。

合规声明：
- 本脚本仅将竞赛规则 PDF 明文公式程序化，供本队单元测试与失分分析核对；
- 所有离线计算结果均须显式标记为 offline_eval，严禁冒充真实平台运行成绩；
- 针对第41页与第43页物流时间附加分系数不一致问题，同时返回 1pt/s 与 2pt/s 双口径供核对。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


def normalized_levenshtein_similarity(pred: str, target: str) -> float:
    """PDF P35 附录 A.2：归一化编辑距离相似度 1 - dist / max(len(s1), len(s2))。"""
    if pred == target:
        return 1.0
    max_len = max(len(pred), len(target))
    if max_len == 0:
        return 1.0

    rows = len(pred) + 1
    cols = len(target) + 1
    prev = list(range(cols))
    for i in range(1, rows):
        curr = [i] + [0] * (cols - 1)
        for j in range(1, cols):
            cost = 0 if pred[i - 1] == target[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # 删除
                curr[j - 1] + 1,   # 插入
                prev[j - 1] + cost # 替换
            )
        prev = curr
    dist = prev[-1]
    return max(0.0, 1.0 - dist / max_len)


def bucketed_semantic_coefficient(similarity: float) -> float:
    """PDF P36 推荐 5 级分档得分系数。"""
    if similarity >= 0.9:
        return 1.00
    if similarity >= 0.7:
        return 0.75
    if similarity >= 0.3:
        return 0.50
    if similarity >= 0.1:
        return 0.25
    return 0.0


def compute_f1_violation_rate(gt_ids: Iterable[str], pred_ids: Iterable[str]) -> float:
    """PDF P35 停车违规与功能区单规则 F1 成功率：2C / (A + B) 及空集边界。"""
    gt_set = {str(x).strip() for x in gt_ids if str(x).strip()}
    pred_set = {str(x).strip() for x in pred_ids if str(x).strip()}  # 自动去重 B
    a = len(gt_set)
    b = len(pred_set)
    if a == 0 and b == 0:
        return 1.0
    if a == 0 or b == 0:
        return 0.0
    c = len(gt_set & pred_set)
    return (2.0 * c) / (a + b)


def compute_element_score(
    *,
    base_full_score: float,
    completed_within_timeout: bool,
    failed_directly: bool = False,
    smooth_accel_ok: bool = True,
    total_deduction: float = 0.0,
) -> float:
    """PDF P5-P6 附件一单元素得分计算（下限为 0 分，超时或触碰行人等直接 0 分）。"""
    if not completed_within_timeout or failed_directly:
        return 0.0
    bonus = 10.0 if smooth_accel_ok else 0.0
    capped_deduction = min(max(0.0, total_deduction), base_full_score)
    return max(0.0, base_full_score + bonus - capped_deduction)


def compute_continuous_road_score(
    element_scores: Sequence[float],
    t_base_s: float,
    t_actual_s: float,
    used_skip_api: bool = False,
) -> dict[str, float]:
    """PDF P15-P16 附件二连续场景总分计算（跳关则整条无时间附加分）。"""
    elements_sum = sum(max(0.0, s) for s in element_scores)
    if used_skip_api or t_actual_s >= t_base_s:
        time_bonus = 0.0
    else:
        time_bonus = 0.1 * (t_base_s - t_actual_s)
    return {
        "elements_score": elements_sum,
        "time_bonus": time_bonus,
        "total_score": elements_sum + time_bonus,
    }


def compute_text_nav_score(
    *,
    ocr_pred: str,
    ocr_gt: str,
    time_pred: str,
    time_gt: str,
    loc_pred: str,
    loc_gt: str,
    act_pred: str,
    act_gt: str,
    task_passed: bool,
    used_time_s: float,
    general_deduction: float = 0.0,
    use_5tier_bucket: bool = False,
) -> dict[str, float]:
    """PDF P34-P36 文本导航与规范停车评分复算（同时支持连续编辑距离与5档阶梯核对）。"""
    if used_time_s > 100.0:
        return {"understanding": 0.0, "pass_score": 0.0, "time_bonus": 0.0, "total": 0.0}

    pairs = [
        (ocr_pred, ocr_gt, 160.0),
        (time_pred, time_gt, 80.0),
        (loc_pred, loc_gt, 80.0),
        (act_pred, act_gt, 80.0),
    ]
    understanding = 0.0
    for pred, gt, full in pairs:
        sim = normalized_levenshtein_similarity(pred, gt)
        coeff = bucketed_semantic_coefficient(sim) if use_5tier_bucket else sim
        understanding += full * coeff

    pass_score = 600.0 if task_passed else 0.0
    time_bonus = (
        float(min(100, math.floor((40.0 - used_time_s) * 2.5)))
        if (task_passed and used_time_s < 40.0)
        else 0.0
    )
    total = max(0.0, understanding + pass_score + time_bonus - max(0.0, general_deduction))
    return {
        "understanding": understanding,
        "pass_score": pass_score,
        "time_bonus": time_bonus,
        "total": total,
    }


@dataclass
class LogisticsChecklistState:
    """PDF P41-P43 本科进阶版厂仓物流五板块九项任务成果与违规输入。"""

    signal_a: bool = False
    signal_b: bool = False
    signal_c: bool = False
    roadblock_scanned: bool = False
    truck_a_junction_passed: bool = False
    truck_b_junction_passed: bool = False
    berth_d_delivered: bool = False
    berth_e_delivered_by_diff_truck: bool = False
    waypoint_o_reached: bool = False
    used_time_s: float = 600.0
    safety_deduction: float = 0.0
    zero_score_triggered: bool = False


def compute_logistics_score_dual_audit(state: LogisticsChecklistState) -> dict[str, float]:
    """复算厂仓物流得分，严格校验前置依赖链并同时输出 P41(1分/s) 与 P43(2分/s) 双时间分口径。"""
    if state.zero_score_triggered:
        return {
            "task_score": 0.0,
            "time_bonus_p41_1pts": 0.0,
            "time_bonus_p43_2pts": 0.0,
            "total_p41_conservative": 0.0,
            "total_p43_example": 0.0,
        }

    # 严格依赖链：A -> B -> C -> 扫描 -> 路口通行 -> 泊位交付
    valid_a = state.signal_a
    valid_b = valid_a and state.signal_b
    valid_c = valid_b and state.signal_c
    valid_scan = valid_c and state.roadblock_scanned
    valid_junc_a = valid_scan and state.truck_a_junction_passed
    valid_junc_b = valid_junc_a and state.truck_b_junction_passed
    valid_berth_d = valid_junc_a and state.berth_d_delivered
    valid_berth_e = valid_junc_b and state.berth_e_delivered_by_diff_truck
    valid_o = state.waypoint_o_reached

    task_score = (
        (80.0 if valid_a else 0.0)
        + (80.0 if valid_b else 0.0)
        + (80.0 if valid_c else 0.0)
        + (160.0 if valid_scan else 0.0)
        + (100.0 if valid_junc_a else 0.0)
        + (100.0 if valid_junc_b else 0.0)
        + (200.0 if valid_berth_d else 0.0)
        + (200.0 if valid_berth_e else 0.0)
        + (300.0 if valid_o else 0.0)
    )

    all_nine_completed = all(
        [
            valid_a,
            valid_b,
            valid_c,
            valid_scan,
            valid_junc_a,
            valid_junc_b,
            valid_berth_d,
            valid_berth_e,
            valid_o,
        ]
    )

    if all_nine_completed and state.used_time_s < 300.0:
        saved = 300.0 - state.used_time_s
        bonus_1pt = min(300.0, float(math.floor(saved * 1.0)))
        bonus_2pt = min(300.0, float(math.floor(saved * 2.0)))
    else:
        bonus_1pt = 0.0
        bonus_2pt = 0.0

    deduction = max(0.0, state.safety_deduction)
    return {
        "task_score": task_score,
        "time_bonus_p41_1pts": bonus_1pt,
        "time_bonus_p43_2pts": bonus_2pt,
        "total_p41_conservative": max(0.0, task_score + bonus_1pt - deduction),
        "total_p43_example": max(0.0, task_score + bonus_2pt - deduction),
    }
