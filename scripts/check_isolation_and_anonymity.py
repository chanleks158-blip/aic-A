"""工作区隔离边界与匿名提交包敏感信息自检脚本。

用途：
1. 检查当前 Team_A 根目录内是否存在指向工作区外部的符号链接/目录联接；
2. 扫描候选提交目录（如 submission/candidate 或 submission/frozen），拦截：
   - 个人绝对路径（如 C:\\Users\\、/home/、E:\\反重力）；
   - 明文密码/Token 特征、.git 目录、.env 私密文件；
   - 自定义敏感词列表（队长可在 private/sensitive_terms.txt 配置本校名、队员姓名用于本地脱敏自检）。
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Iterable, List


SUSPICIOUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Windows个人路径", re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+", re.IGNORECASE)),
    ("本机父工作区路径", re.compile(r"反重力")),
    ("Linux家目录路径", re.compile(r"/home/[a-zA-Z0-9_-]+/")),
    ("疑似明文密钥赋值", re.compile(r"(password|passwd|access_token|api_key|secret_key)\s*=\s*['\"][^'\"]+['\"]", re.IGNORECASE)),
    ("中国大陆手机号格式", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
)

FORBIDDEN_SUBMISSION_NAMES: frozenset[str] = frozenset({".git", ".env", "private"})


def check_workspace_symlinks(root: Path) -> List[str]:
    resolved_root = root.resolve()
    issues: List[str] = []
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current = Path(dirpath)
        for name in list(dirnames) + filenames:
            p = current / name
            try:
                if p.is_symlink():
                    target = p.resolve()
                    if not str(target).startswith(str(resolved_root)):
                        issues.append(f"外部符号链接越界: {p} -> {target}")
            except OSError as exc:
                issues.append(f"路径检查异常: {p} ({exc})")
    return issues


def scan_submission_directory(sub_dir: Path, custom_terms: Iterable[str] = ()) -> List[str]:
    issues: List[str] = []
    if not sub_dir.exists():
        return issues

    terms = [t.strip() for t in custom_terms if t.strip()]
    for dirpath, dirnames, filenames in os.walk(sub_dir):
        current = Path(dirpath)
        for d in list(dirnames):
            if d in FORBIDDEN_SUBMISSION_NAMES:
                issues.append(f"禁止打入匿名包的目录: {current / d}")
                dirnames.remove(d)

        for fname in filenames:
            if fname in FORBIDDEN_SUBMISSION_NAMES or fname.endswith(".env"):
                issues.append(f"禁止打入匿名包的文件: {current / fname}")
                continue
            fpath = current / fname
            if fpath.suffix.lower() in {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".cfg", ".sh", ".ps1"}:
                try:
                    content = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for label, pat in SUSPICIOUS_PATTERNS:
                    match = pat.search(content)
                    if match:
                        issues.append(f"[{label}] {fpath}: 命中 '{match.group(0)}'")
                for term in terms:
                    if term in content:
                        issues.append(f"[实名敏感词] {fpath}: 命中 '{term}'")
    return issues


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Team_A 工作区隔离与匿名包合规自检")
    parser.add_argument("--root", type=Path, default=Path("."), help="Team_A 根目录")
    parser.add_argument("--scan-submission", type=Path, default=None, help="待扫描的提交目录")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    print(f"[Team_A Compliance] 核验根目录: {root}")
    issues = check_workspace_symlinks(root)

    custom_terms: List[str] = []
    terms_file = root / "private" / "sensitive_terms.txt"
    if terms_file.exists():
        custom_terms = terms_file.read_text(encoding="utf-8", errors="ignore").splitlines()

    if args.scan_submission is not None:
        issues.extend(scan_submission_directory(args.scan_submission.resolve(), custom_terms))

    if issues:
        print("[FAIL] 发现合规/隔离风险项：")
        for item in issues:
            print(f"  - {item}")
        return 1

    print("[PASS] 隔离边界与匿名检查全部通过（0 违规项）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
