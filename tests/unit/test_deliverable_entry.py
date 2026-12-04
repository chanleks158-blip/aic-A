"""统一主入口 main.py 与匿名交付包构建脚本的离线回归测试。"""

from __future__ import annotations

from pathlib import Path

import main as unified_main
from scripts.build_deliverable import build_deliverable


def test_main_cli_routing_and_info(capsys) -> None:
    assert unified_main.resolve_runner_name("auto") == "urban_and_vla"
    assert unified_main.resolve_runner_name("single") == "urban_and_vla"
    assert unified_main.resolve_runner_name("urban") == "urban_and_vla"
    assert unified_main.resolve_runner_name("vla") == "urban_and_vla"
    assert unified_main.resolve_runner_name("logistics") == "logistics"
    assert unified_main.resolve_runner_name("port") == "logistics"

    rc = unified_main.main(["--info"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "27/27" in captured
    assert "3/3" in captured


def test_build_deliverable_produces_clean_anonymous_package(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    code_dir, zip_path, issues = build_deliverable(repo_root, tmp_path, create_zip=True)

    assert issues == []
    assert (code_dir / "main.py").is_file()
    assert (code_dir / "requirements.txt").is_file()
    assert (code_dir / "README.md").is_file()
    assert (code_dir / "SHA256SUMS.txt").is_file()
    assert (code_dir / "scripts" / "run_urban_live.py").is_file()
    assert (code_dir / "scripts" / "run_vla_live.py").is_file()
    assert (code_dir / "scripts" / "run_logistics_live.py").is_file()
    assert (code_dir / "docs" / "THIRD_PARTY.md").is_file()
    assert (code_dir / "docs" / "AI_USAGE.md").is_file()
    assert (code_dir / "docs" / "CONTRIBUTIONS.md").is_file()
    assert not (code_dir / ".git").exists()
    assert not (code_dir / "private").exists()
    assert not (code_dir / "final").exists()
    assert zip_path is not None and zip_path.is_file() and zip_path.stat().st_size > 10_000
    assert (tmp_path / "DELIVERY_MANIFEST.md").is_file()
