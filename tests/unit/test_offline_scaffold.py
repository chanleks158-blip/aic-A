"""不依赖真实平台 SDK 的纯逻辑离线单元测试（验证规则复算、白名单隔离与匿名自检）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.score_calculator import (
    LogisticsChecklistState,
    compute_continuous_road_score,
    compute_element_score,
    compute_f1_violation_rate,
    compute_logistics_score_dual_audit,
    compute_text_nav_score,
    normalized_levenshtein_similarity,
)
from scripts.check_isolation_and_anonymity import scan_submission_directory
from src.adapters.schemas import ObstacleType
from src.adapters.whitelist_guard import TaskFieldPolicy, WhitelistGuard
from src.safety.rule_monitor import RuleKinematicsMonitor


def test_papking_slot_enum_compatibility() -> None:
    """验证 PDF P46 PAPKING_SLOT = 30 原始拼写与标准 PARKING_SLOT 双向兼容。"""
    assert ObstacleType.PAPKING_SLOT == 30
    assert ObstacleType.PARKING_SLOT == 30
    assert WhitelistGuard.is_parking_slot_obstacle(30)
    assert WhitelistGuard.is_parking_slot_obstacle("ObstacleType.PAPKING_SLOT")


def test_whitelist_guard_blocks_referee_fields() -> None:
    policy = TaskFieldPolicy(
        task_id="element_01",
        allowed_top_fields=frozenset({"pose_gnss", "data_main_vehicle", "scene_status"}),
    )
    guard = WhitelistGuard(policy)
    raw_msg = {
        "pose_gnss": {"pos_x": 10.0, "pos_y": 2.0, "gt_hidden_offset": 0.01},
        "data_main_vehicle": {"speed": 8.0},
        "referee_internal_score": 100,
        "unlisted_sensor_dump": [1, 2, 3],
    }
    clean = guard.filter_mapping(raw_msg)
    assert set(clean.keys()) == {"pose_gnss", "data_main_vehicle"}
    assert "gt_hidden_offset" not in clean["pose_gnss"]
    assert "referee_internal_score" in guard.dropped_fields_log
    assert "pose_gnss.gt_hidden_offset" in guard.dropped_fields_log


def test_f1_violation_boundary_cases() -> None:
    """核对 PDF P35 边界：A=0,B=0 -> 1；单侧为空 -> 0；重复上报自动去重。"""
    assert compute_f1_violation_rate([], []) == 1.0
    assert compute_f1_violation_rate([], ["V01"]) == 0.0
    assert compute_f1_violation_rate(["V01"], []) == 0.0
    # A=2, 去重后 B=2, 报对 C=1 -> 2*1/(2+2) = 0.5
    assert compute_f1_violation_rate(["V01", "V02"], ["V01", "V01", "V99"]) == pytest.approx(0.5)


def test_text_nav_standard_split_full_score() -> None:
    """核对 PDF P36 表 A.4 标准拆分示例与耗时低于40s的时间附加分。"""
    full_text = "在 100 秒内到达锦汇华庭 B 栋一单元门口，并且全程不得超过 30km/h"
    res = compute_text_nav_score(
        ocr_pred=full_text,
        ocr_gt=full_text,
        time_pred="在 100 秒内",
        time_gt="在 100 秒内",
        loc_pred="锦汇华庭 B 栋一单元门口",
        loc_gt="锦汇华庭 B 栋一单元门口",
        act_pred="到达，并且全程不得超过 30km/h",
        act_gt="到达，并且全程不得超过 30km/h",
        task_passed=True,
        used_time_s=32.0,  # (40 - 32) * 2.5 = 20 分
    )
    assert normalized_levenshtein_similarity("在 100 秒内", "在 100 秒内") == 1.0
    assert res["understanding"] == pytest.approx(400.0)
    assert res["pass_score"] == pytest.approx(600.0)
    assert res["time_bonus"] == pytest.approx(20.0)
    assert res["total"] == pytest.approx(1020.0)


def test_element_and_continuous_road_skip_penalty() -> None:
    s1 = compute_element_score(base_full_score=200.0, completed_within_timeout=True, smooth_accel_ok=True, total_deduction=20.0)
    assert s1 == pytest.approx(190.0)  # 200 + 10 - 20
    # 超时直接 0 分
    assert compute_element_score(base_full_score=200.0, completed_within_timeout=False) == 0.0

    # 连续场景1基准 180s，实际 150s -> 若未跳关加 0.1 * 30 = 3 分；若跳关则时间分为 0
    normal = compute_continuous_road_score([110, 110, 110, 110, 210], t_base_s=180.0, t_actual_s=150.0, used_skip_api=False)
    skipped = compute_continuous_road_score([110, 0, 110, 110, 210], t_base_s=180.0, t_actual_s=150.0, used_skip_api=True)
    assert normal["time_bonus"] == pytest.approx(3.0)
    assert skipped["time_bonus"] == 0.0


def test_logistics_pdf_page43_examples_and_zero_trigger() -> None:
    """精确复现 PDF P43 示例1（226s，扣100分 -> 示例口径1348分）与示例3（穿越封闭区直接归零）。"""
    ex1 = LogisticsChecklistState(
        signal_a=True,
        signal_b=True,
        signal_c=True,
        roadblock_scanned=True,
        truck_a_junction_passed=True,
        truck_b_junction_passed=True,
        berth_d_delivered=True,
        berth_e_delivered_by_diff_truck=True,
        waypoint_o_reached=True,
        used_time_s=226.0,
        safety_deduction=100.0,
        zero_score_triggered=False,
    )
    res1 = compute_logistics_score_dual_audit(ex1)
    assert res1["task_score"] == pytest.approx(1300.0)
    assert res1["time_bonus_p43_2pts"] == pytest.approx(148.0)
    assert res1["total_p43_example"] == pytest.approx(1348.0)
    assert res1["total_p41_conservative"] == pytest.approx(1274.0)  # 1300 + 74 - 100

    # 示例3：触发穿越封闭道路 -> 直接 0 分
    ex3 = LogisticsChecklistState(signal_a=True, waypoint_o_reached=True, used_time_s=150.0, zero_score_triggered=True)
    assert compute_logistics_score_dual_audit(ex3)["total_p43_example"] == 0.0


def test_kinematics_monitor_and_anonymity_scanner(tmp_path: Path) -> None:
    monitor = RuleKinematicsMonitor(speed_limit_kmh=30.0, max_abs_accel_mps2=5.0)
    # dt=0.1s, 速度从 0 -> 0.8 m/s (a=8 m/s^2 > 5)
    rep = monitor.audit_speed_trace([0.0, 0.8, 9.0], dt_s=0.1)
    assert rep.overspeed_detected is True  # 9 m/s = 32.4 km/h > 30
    assert rep.accel_exceeded_5mps2 is True
    assert rep.smooth_bonus_eligible is False

    # 匿名提交包扫描器应拦截包含个人路径或姓名的文件
    bad_pkg = tmp_path / "candidate"
    bad_pkg.mkdir()
    (bad_pkg / "main.py").write_text('# Author: 张三 from C:\\Users\\lenovo\\secret\n', encoding="utf-8")
    issues = scan_submission_directory(bad_pkg, custom_terms=["张三"])
    assert len(issues) >= 2
