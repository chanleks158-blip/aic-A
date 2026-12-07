"""统一参赛算法主入口（单车城市 / 连续道路 / VLA 多模态 / 多车协同）。

默认模式（`python main.py`）：
    通过官方 `metacar` SDK 握手连接元动力客户端，并依据平台下发的 `static_data`
    自动分发：
    - 城市单元素场景（27 项）与连续道路场景（C-01 ~ C-05）
    - VLA 多模态理解与巡检场景（M-01 ~ M-03，检测到 `static_data.vla_extension` 时自动切换）

多车协同模式（`python main.py --mode logistics`）：
    通过官方 `metacar-multiagent` SDK 握手连接多车协同场景（如港口迷雾）。

示例：
    python main.py
    python main.py --mode single
    python main.py --mode logistics
    python main.py --info
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


VERIFIED_COVERAGE_SUMMARY = (
    "初赛终版统一交付基线（初赛全集 35/35 核心题 + 11/11 新增泛化变体全员 ≥90%，初赛不涉及港口迷雾）：\n"
    "  - 城市道路单项场景 (01-27): 27/27 满分 (4070.00 / 4070)\n"
    "  - 连续道路场景 (C-01 ~ C-05 + 4 泛化变体): 原版 5/5 (6205.70 / 6360，C-05 2076.20 排行榜#15)；泛化变体 91.2%~100%\n"
    "  - VLA 多模态场景 (M-01 ~ M-03 + 7 泛化变体): 原版 3/3 满分且终版无回归复测通过；泛化变体 5 个 1000 + 2 个 900+ (0 碰撞)\n"
    "  - 多车协同 (PORT-FOG-01): 初赛不涉及；复赛/进阶可通过 --mode logistics 启动"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="AIC 智能驾驶感知与决策仿真专项赛统一运行入口",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "single", "urban", "vla", "logistics", "port"),
        default="auto",
        help="运行模式：auto/single/urban/vla 自动连接单车/连续/VLA 场景；logistics/port 启动多车协同场景。",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="仅输出当前交付基线覆盖范围与入口说明，不连接仿真客户端。",
    )
    return parser


def resolve_runner_name(mode: str) -> str:
    if mode in ("logistics", "port"):
        return "logistics"
    return "urban_and_vla"


def _ensure_utf8_console() -> None:
    """防止 Windows 默认 GBK 控制台输出 m/s² 等字符时触发 UnicodeEncodeError 崩溃。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_console()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.info:
        print(VERIFIED_COVERAGE_SUMMARY)
        return 0

    runner = resolve_runner_name(args.mode)
    if runner == "logistics":
        from scripts.run_logistics_live import run as run_logistics

        run_logistics()
        return 0

    from scripts.run_urban_live import run_once as run_urban_or_vla

    run_urban_or_vla()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
