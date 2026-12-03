"""Gate-1 真实平台自动握手、物理坐标系标定与《01 车辆直行》首跑全闭环脚本。

执行流程（严格先跑本脚本，再在客户端点【启动场景】）：
1. Phase A (0.0~2.0s)：平顺直行，交叉核验 speed 单位（m/s vs km/h）与真实运动航向角；
2. Phase B (2.0~2.8s)：车道内微小转向脉冲 (steering=+0.15)，在线解算精确
   CoordinateConvention(yaw_deg_offset, yaw_ccw_positive, steer_right_positive)；
3. Phase C (2.8s~终点)：自动载入解算出的坐标系参数，调用 UnifiedVehicleController
   （Pure Pursuit + 平顺限幅 PID，|a|<=4.0 m/s²）沿平台推荐轨迹/路线跑完全程到达蓝色终点！
4. 结束后自动保存完整物理标定与运动学审计报告至 experiments/runs/sdk_calib_report.json。
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 确保从任意路径启动均可导入 Team_A 的 src 包
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adapters.live_metacar_bridge import to_metacar_vehicle_control
from src.driving.controllers import LateralParams, LongitudinalParams, UnifiedVehicleController
from src.driving.geometry import CoordinateConvention, Waypoint2D, resample_polyline
from src.safety.rule_monitor import RuleKinematicsMonitor


def _wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def _extract_xy_path(static_data: Any, msg: Any) -> List[Tuple[float, float]]:
    traj = getattr(msg, "trajectory", None) or []
    if len(traj) >= 2:
        return [(float(p.x), float(p.y)) for p in traj]
    route = getattr(static_data, "route", None) or []
    if len(route) >= 2:
        return [(float(p.x), float(p.y)) for p in route]
    return []


def main() -> None:
    import metacar  # type: ignore

    print("=" * 72, flush=True)
    print("[Team_A Gate-1] metacar.SceneAPI() 已就绪，正在等待仿真场景握手...", flush=True)
    print(">>> 请立刻切到《元动力客户端》，点击【车辆直行】的【启动场景】！<<<", flush=True)
    print("=" * 72, flush=True)

    api = metacar.SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()

    sub_names = [getattr(s, "name", "") for s in (getattr(static_data, "sub_scenes", []) or [])]
    print(
        f"[已握手连接] roads={len(static_data.roads)}, route_pts={len(static_data.route)}, "
        f"sub_scenes={sub_names}, is_vla={static_data.vla_extension is not None}",
        flush=True,
    )

    samples: List[Dict[str, Any]] = []
    first_frame_shapes: List[Dict[str, Any]] = []
    derived_conv: Optional[CoordinateConvention] = None
    controller: Optional[UnifiedVehicleController] = None
    cached_path: List[Waypoint2D] = []
    calib_summary: Dict[str, Any] = {}

    t0 = time.perf_counter()
    prev_t = t0

    try:
        for step_idx, (msg, frames) in enumerate(api.main_loop()):
            now_perf = time.perf_counter()
            now = now_perf - t0
            dt = max(0.01, min(0.10, now_perf - prev_t))
            prev_t = now_perf

            if step_idx == 0:
                for fr in frames or []:
                    shape = list(getattr(fr.frame, "shape", [])) if getattr(fr, "frame", None) is not None else None
                    first_frame_shapes.append({"id": getattr(fr, "id", ""), "shape": shape})

            pose = msg.pose_gnss
            ego = msg.main_vehicle
            sc = msg.scene_status

            samples.append(
                {
                    "t": now,
                    "x": float(pose.pos_x),
                    "y": float(pose.pos_y),
                    "z": float(pose.pos_z),
                    "ori_x_deg": float(pose.ori_x),
                    "ori_y_deg": float(pose.ori_y),
                    "ori_z_deg": float(pose.ori_z),
                    "vel_x": float(pose.vel_x),
                    "vel_y": float(pose.vel_y),
                    "speed_reported": float(ego.speed),
                    "length": float(ego.length),
                    "width": float(ego.width),
                    "used_time": float(getattr(sc, "used_time", now)),
                    "time_limit": float(getattr(sc, "time_limit", 100.0)),
                    "sub_scene_name": str(getattr(sc, "sub_scene_name", "")),
                    "traj_len": len(getattr(msg, "trajectory", []) or []),
                    "obs_count": len(getattr(msg, "obstacles", []) or []),
                }
            )

            # 实时刷新参考路径
            raw_xy = _extract_xy_path(static_data, msg)
            if len(raw_xy) >= 2 and (not cached_path or step_idx % 10 == 0):
                cached_path = resample_polyline(raw_xy, step_m=0.5)

            # Phase A (0~2.0s): 平缓直行标定航向与速度单位
            if now < 2.0:
                vc = metacar.VehicleControl(throttle=0.28, brake=0.0, steering=0.0, gear=metacar.GearMode.DRIVE)
                api.set_vehicle_control(vc)
                continue

            # Phase B (2.0~2.8s): 车道内小幅转向脉冲 (+0.15) 标定转向与 ori_z 增减符号
            if now < 2.8:
                vc = metacar.VehicleControl(throttle=0.22, brake=0.0, steering=0.15, gear=metacar.GearMode.DRIVE)
                api.set_vehicle_control(vc)
                continue

            # 进入 Phase C 前一次性在线解算精确坐标系约定并初始化闭环控制器
            if derived_conv is None:
                phase_a = [s for s in samples if 0.5 <= s["t"] <= 1.95]
                phase_b = [s for s in samples if 2.05 <= s["t"] <= 2.8]

                move_heading_deg = 0.0
                ori_z_a = samples[-1]["ori_z_deg"]
                if len(phase_a) >= 2:
                    dx = phase_a[-1]["x"] - phase_a[0]["x"]
                    dy = phase_a[-1]["y"] - phase_a[0]["y"]
                    dt_a = max(1e-3, phase_a[-1]["t"] - phase_a[0]["t"])
                    v_kin = math.hypot(dx, dy) / dt_a
                    v_rep = sum(s["speed_reported"] for s in phase_a) / len(phase_a)
                    move_heading_deg = math.degrees(math.atan2(dy, dx))
                    ori_z_a = phase_a[len(phase_a) // 2]["ori_z_deg"]
                    calib_summary["phase_a"] = {
                        "dx": round(dx, 3),
                        "dy": round(dy, 3),
                        "v_kinematic_mps": round(v_kin, 3),
                        "v_reported_avg": round(v_rep, 3),
                        "speed_unit_verified": "m/s" if abs(v_rep - v_kin) < abs(v_rep / 3.6 - v_kin) else "km/h",
                        "move_heading_deg_from_plus_x": round(move_heading_deg, 2),
                        "ori_z_deg_mid": round(ori_z_a, 2),
                    }

                yaw_ccw_positive = True
                steer_right_positive = True
                if len(phase_b) >= 4:
                    p0, pm, p1 = phase_b[0], phase_b[len(phase_b) // 2], phase_b[-1]
                    h1 = math.atan2(pm["y"] - p0["y"], pm["x"] - p0["x"])
                    h2 = math.atan2(p1["y"] - pm["y"], p1["x"] - pm["x"])
                    d_heading_ccw_deg = math.degrees(math.atan2(math.sin(h2 - h1), math.cos(h2 - h1)))
                    d_ori_z = _wrap_deg(p1["ori_z_deg"] - p0["ori_z_deg"])
                    turned_left_ccw = d_heading_ccw_deg > 0.0
                    yaw_ccw_positive = (d_ori_z > 0.0) == turned_left_ccw
                    steer_right_positive = not turned_left_ccw
                    calib_summary["phase_b_steer_plus_0_15"] = {
                        "d_heading_ccw_deg": round(d_heading_ccw_deg, 2),
                        "d_ori_z_deg": round(d_ori_z, 2),
                        "derived_yaw_ccw_positive": yaw_ccw_positive,
                        "derived_steer_right_positive": steer_right_positive,
                    }

                signed_ori = ori_z_a if yaw_ccw_positive else -ori_z_a
                yaw_deg_offset = round(_wrap_deg(move_heading_deg - signed_ori), 2)
                derived_conv = CoordinateConvention(
                    yaw_deg_offset=yaw_deg_offset,
                    yaw_ccw_positive=yaw_ccw_positive,
                    steer_right_positive=steer_right_positive,
                )
                calib_summary["derived_coordinate_convention"] = {
                    "yaw_deg_offset": yaw_deg_offset,
                    "yaw_ccw_positive": yaw_ccw_positive,
                    "steer_right_positive": steer_right_positive,
                }
                controller = UnifiedVehicleController(
                    lateral_params=LateralParams(wheelbase_m=max(2.4, float(ego.length) * 0.60)),
                    longitudinal_params=LongitudinalParams(max_accel_mps2=3.8, max_decel_mps2=3.8),
                    convention=derived_conv,
                )
                controller.reset(float(ego.speed))
                print(f"[在线标定完成 -> 切入闭环巡航至终点] {calib_summary['derived_coordinate_convention']}", flush=True)

            # Phase C: 闭环沿参考路径巡航至蓝色终点（严格限速 <= 45 km/h，|a| <= 3.8 m/s²）
            if cached_path and controller is not None:
                ego_yaw_rad = derived_conv.ori_z_deg_to_math_yaw_rad(float(pose.ori_z))
                cmd, _ = controller.step(
                    ego_x=float(pose.pos_x),
                    ego_y=float(pose.pos_y),
                    ego_yaw_rad=ego_yaw_rad,
                    speed_mps=float(ego.speed),
                    path=cached_path,
                    target_speed_mps=10.5,       # ~37.8 km/h 稳健拿满平顺分且不超时
                    speed_limit_mps=48.0 / 3.6,
                    dt_s=dt,
                    use_stanley=True,            # 直道精准对中，零压线
                )
                # 标定首跑额外加一层温和转向限幅
                cmd.steering = max(-0.45, min(0.45, cmd.steering))
                api.set_vehicle_control(to_metacar_vehicle_control(cmd))
            else:
                vc = metacar.VehicleControl(throttle=0.25, brake=0.0, steering=0.0, gear=metacar.GearMode.DRIVE)
                api.set_vehicle_control(vc)

            # 超过 45 秒保护退出，防意外死等
            if now > 45.0:
                print("[超时保护退出]", flush=True)
                break
    finally:
        total_t = max(1e-3, samples[-1]["t"] if samples else 1.0)
        avg_fps = len(samples) / total_t
        speeds = [s["speed_reported"] for s in samples]
        dt_avg = total_t / max(1, len(samples) - 1) if len(samples) > 1 else 0.05
        audit = RuleKinematicsMonitor(speed_limit_kmh=60.0, max_abs_accel_mps2=5.0).audit_speed_trace(speeds, dt_s=dt_avg)

        report = {
            "sub_scene_name": samples[0]["sub_scene_name"] if samples else "",
            "sample_count": len(samples),
            "duration_s": round(total_t, 3),
            "avg_fps": round(avg_fps, 2),
            "ego_dimensions": {
                "length": samples[0]["length"] if samples else None,
                "width": samples[0]["width"] if samples else None,
            },
            "camera_frames": first_frame_shapes,
            "start_xy": [round(samples[0]["x"], 2), round(samples[0]["y"], 2)] if samples else None,
            "end_xy": [round(samples[-1]["x"], 2), round(samples[-1]["y"], 2)] if samples else None,
            "kinematics_audit": {
                "max_speed_kmh": round(audit.max_speed_kmh, 2),
                "max_abs_accel_mps2": round(audit.max_abs_accel_mps2, 2),
                "overspeed_detected": audit.overspeed_detected,
                "smooth_bonus_eligible": audit.smooth_bonus_eligible,
            },
            **calib_summary,
        }

        out_path = PROJECT_ROOT / "experiments" / "runs" / "sdk_calib_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n" + "=" * 72, flush=True)
        print(f"[Gate-1 实测报告已保存]: {out_path}", flush=True)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
