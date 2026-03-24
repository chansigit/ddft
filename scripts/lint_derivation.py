#!/usr/bin/env python3
"""
lint_derivation.py

检查推导和证明文档的结构质量。
用法:
  python scripts/lint_derivation.py docs/proofs/my-proof.md
  python scripts/lint_derivation.py docs/derivations/          # 检查整个目录
  python scripts/lint_derivation.py                            # 检查所有推导+证明目录

作为 Claude Code Hook 使用时 (PostToolUse, matcher: Write):
  接收 $FILE_PATH，只在文件属于 docs/derivations/ 或 docs/proofs/ 时执行检查。
"""

import sys
import re
from pathlib import Path
from dataclasses import dataclass, field

# ============================================================
# 配置：根据你的推导规范调整
# ============================================================

# 推导文档应包含的结构标记（任意匹配即可）
DERIVATION_MARKERS = {
    "step_numbering": {
        "description": "推导步骤应有编号（Step 1, 步骤1, 等）",
        "patterns": [
            r"(?i)(step\s+\d|步骤\s*\d|第\s*\d\s*步)",
            r"^\s*\d+\.\s+",  # markdown 有序列表也算
        ],
        "min_occurrences": 2,  # 至少两步才算推导
        "severity": "error",
    },
    "justification": {
        "description": "每步推导应有理由说明（because, since, 因为, 由于, by, from）",
        "patterns": [
            r"(?i)\b(because|since|therefore|thus|hence|by definition|from|it follows|implies)\b",
            r"(因为|由于|因此|所以|根据|由此可得|推出)",
        ],
        "min_occurrences": 2,
        "severity": "warning",
    },
}

# 证明文档的额外要求
PROOF_MARKERS = {
    "qed_or_conclusion": {
        "description": "证明应有明确的结论标记（QED, □, 证毕, ∎, Conclusion）",
        "patterns": [
            r"(?i)(q\.?e\.?d\.?|∎|□|▪|证毕|得证|proven|this completes the proof|conclusion)",
        ],
        "min_occurrences": 1,
        "severity": "warning",
    },
    "invariant_or_induction": {
        "description": "证明通常需要不变量、归纳或反证等技巧",
        "patterns": [
            r"(?i)(invariant|induction|inductive|base case|contradiction|assume for|不变量|归纳|反证|假设.*成立)",
        ],
        "min_occurrences": 1,
        "severity": "info",
    },
}

# 通用质量检查
QUALITY_CHECKS = {
    "handwaving_phrases": {
        "description": "含糊其辞的表述（推导中应避免）",
        "patterns": [
            r"(?i)\b(obviously|clearly|trivially|it('s| is) (easy|obvious|clear) (to see|that))\b",
            r"(显然|不难看出|容易证明|易知)",
        ],
        "severity": "warning",
        "message": "发现含糊表述 '{}' —— 推导中应展开说明而非跳步",
        "mode": "flag_each",  # 标记每个匹配而非计数
    },
    "todo_or_placeholder": {
        "description": "未完成的占位符",
        "patterns": [
            r"(?i)\b(TODO|FIXME|HACK|XXX|TBD|PLACEHOLDER)\b",
            r"(待补充|待完善|这里需要|暂时跳过)",
            r"\.\.\.\s*$",  # 行尾省略号
        ],
        "severity": "error",
        "message": "发现未完成标记 '{}' —— 推导不应有占位符",
        "mode": "flag_each",
    },
    "undefined_variables": {
        "description": "使用了未定义的数学符号",
        "patterns": [
            # 检测 "let X" 或 "define X" 或 "where X" 来建立已定义变量
            # 这是个粗略检查，不做完整的符号分析
        ],
        "severity": "info",
        "skip": True,  # 太难自动检查，跳过
    },
}

# 最低文档长度
MIN_DERIVATION_LENGTH = 200  # 字符
MIN_PROOF_LENGTH = 300


@dataclass
class LintIssue:
    severity: str  # error, warning, info
    message: str
    line: int | None = None


@dataclass
class LintResult:
    filepath: str
    issues: list[LintIssue] = field(default_factory=list)
    doc_type: str = "derivation"  # derivation or proof

    @property
    def passed(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")


def detect_doc_type(filepath: Path, text: str) -> str:
    path_str = str(filepath).lower()
    if "proof" in path_str:
        return "proof"
    text_lower = text[:500].lower()
    if any(w in text_lower for w in ["proof", "theorem", "lemma", "证明", "定理", "引理"]):
        return "proof"
    return "derivation"


def check_markers(text: str, markers: dict, result: LintResult):
    for name, config in markers.items():
        if config.get("skip"):
            continue

        mode = config.get("mode", "count")
        patterns = config["patterns"]
        severity = config["severity"]
        description = config["description"]
        min_occ = config.get("min_occurrences", 1)

        if mode == "flag_each":
            # 标记每个匹配
            msg_template = config.get("message", "Found '{}' — potential issue")
            for pattern in patterns:
                for match in re.finditer(pattern, text, re.MULTILINE):
                    matched_text = match.group(0).strip()
                    line_num = text[: match.start()].count("\n") + 1
                    result.issues.append(
                        LintIssue(
                            severity=severity,
                            message=msg_template.format(matched_text),
                            line=line_num,
                        )
                    )
        else:
            # 计数模式
            total = 0
            for pattern in patterns:
                total += len(re.findall(pattern, text, re.MULTILINE))

            if total < min_occ:
                result.issues.append(
                    LintIssue(
                        severity=severity,
                        message=f"{description} (found {total}, need ≥{min_occ})",
                    )
                )


def lint_file(filepath: Path) -> LintResult | None:
    result = LintResult(filepath=str(filepath))

    if not filepath.exists():
        result.issues.append(LintIssue("error", f"File not found: {filepath}"))
        return result

    # 只检查 derivations 和 proofs 目录下的文件
    path_parts = set(filepath.parts)
    relevant_dirs = {"derivations", "proofs", "proposals"}
    if not path_parts & relevant_dirs:
        return None  # 不在目标目录，跳过

    text = filepath.read_text(encoding="utf-8")
    result.doc_type = detect_doc_type(filepath, text)

    # 长度检查
    min_len = MIN_PROOF_LENGTH if result.doc_type == "proof" else MIN_DERIVATION_LENGTH
    if len(text.strip()) < min_len:
        result.issues.append(
            LintIssue(
                "error",
                f"Document too short ({len(text.strip())} chars < {min_len}). "
                f"A {result.doc_type} should have substantive content.",
            )
        )

    # 通用推导检查
    check_markers(text, DERIVATION_MARKERS, result)

    # 质量检查（handwaving, TODOs 等）
    check_markers(text, QUALITY_CHECKS, result)

    # 证明专用检查
    if result.doc_type == "proof":
        check_markers(text, PROOF_MARKERS, result)

    return result


def collect_files(args: list[str]) -> list[Path]:
    if args:
        files = []
        for arg in args:
            p = Path(arg)
            if p.is_dir():
                files.extend(sorted(p.rglob("*.md")))
            elif p.suffix == ".md":
                files.append(p)
        return files

    # 默认：扫描所有推导和证明目录
    files = []
    for dirname in ["docs/derivations", "docs/proofs"]:
        d = Path(dirname)
        if d.exists():
            files.extend(sorted(d.rglob("*.md")))
    return files


SEVERITY_ICONS = {"error": "❌", "warning": "⚠️ ", "info": "💡"}


def format_report(results: list[LintResult]) -> str:
    lines = []

    for r in results:
        status = "✅" if r.passed else "❌"
        lines.append(f"\n{status} {r.filepath} ({r.doc_type})")

        if not r.issues:
            lines.append("   All checks passed.")
            continue

        for issue in r.issues:
            icon = SEVERITY_ICONS.get(issue.severity, "?")
            loc = f"L{issue.line}: " if issue.line else ""
            lines.append(f"   {icon} {loc}{issue.message}")

        lines.append(
            f"   Summary: {r.error_count} errors, {r.warning_count} warnings"
        )

    all_passed = all(r.passed for r in results)
    lines.append(
        "\n✅ All derivations look good."
        if all_passed
        else "\n❌ Some derivations need attention."
    )
    return "\n".join(lines)


def main():
    files = collect_files(sys.argv[1:])

    if not files:
        print("No derivation/proof files to check.")
        sys.exit(0)

    results = []
    for f in files:
        r = lint_file(f)
        if r is not None:
            results.append(r)

    if not results:
        print("No relevant files found in derivations/proofs directories.")
        sys.exit(0)

    print(format_report(results))

    if any(not r.passed for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()

