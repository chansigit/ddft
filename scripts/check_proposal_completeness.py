#!/usr/bin/env python3
"""
check_proposal_completeness.py

检查 docs/proposals/ 下的方案文档是否满足 Deep Learning R&D Protocol 的所有必要章节。
用法:
  python scripts/check_proposal_completeness.py                       # 检查所有方案
  python scripts/check_proposal_completeness.py docs/proposals/v1.md  # 检查指定文件

Hook 用法 (TeammateIdle): exit code 2 = 发送反馈让 teammate 继续补全。
"""

import sys
import re
from pathlib import Path
from dataclasses import dataclass, field

# ============================================================
# 必要章节配置 — 与 CLAUDE.md 的 "方案文档必要章节" 对齐
# ============================================================

REQUIRED_SECTIONS = {
    "Prior Work Summary": {
        "aliases": ["prior work", "related work", "相关工作", "existing approaches"],
        "description": "已有方法及其不足",
    },
    "Core Insight": {
        "aliases": ["core insight", "核心思路", "key idea", "main idea"],
        "description": "一句话概括方案为什么能 work",
    },
    "Assumption-Mechanism-Prediction": {
        "aliases": ["assumption", "mechanism", "prediction", "三段式", "a → m → p", "a->m->p"],
        "description": "三段式结构化表述：Assumption → Mechanism → Prediction",
    },
    "Mathematical Formulation": {
        "aliases": ["mathematical formulation", "数学公式", "math", "formulation", "formalization"],
        "description": "完整的 LaTeX 数学定义（Protocol 1: No Code Without Math）",
        "content_check": "latex",
    },
    "Tensor Shape Ledger": {
        "aliases": ["tensor shape", "shape ledger", "张量形状", "shape tracking"],
        "description": "每一层的 Tensor Shape 追踪（Protocol 2）",
        "content_check": "shapes",
    },
    "Architecture": {
        "aliases": ["architecture", "mechanism", "pseudocode", "伪代码", "算法", "步骤"],
        "description": "分步骤的架构描述或伪代码",
    },
    "Gradient Flow Analysis": {
        "aliases": ["gradient flow", "gradient analysis", "梯度流", "梯度分析"],
        "description": "梯度消失/爆炸分析及缓解措施",
    },
    "Complexity Analysis": {
        "aliases": ["complexity", "复杂度", "time complexity", "space complexity", "memory"],
        "description": "时间、空间、GPU 内存分析",
    },
    "Assumptions": {
        "aliases": ["assumptions", "假设", "preconditions"],
        "description": "方案依赖的所有假设",
    },
    "Weak Points": {
        "aliases": ["weak points", "弱点", "limitations", "局限", "risks"],
        "description": "方案最脆弱的方面 + 反思检查清单结果",
        "content_check": "checklist",
    },
    "Divergence from Seed": {
        "aliases": ["divergence from seed", "偏离种子", "changes from original"],
        "description": "与人类原始想法的偏离（仅 seed 衍生方案需要）",
        "optional_unless": "seed",
    },
}

MIN_SECTION_CONTENT_LENGTH = 50


@dataclass
class CheckResult:
    filepath: str
    missing: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    thin_sections: list = field(default_factory=list)
    passed: bool = True


def find_sections_in_text(text: str) -> dict[str, tuple[int, int]]:
    heading_pattern = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)
    matches = list(heading_pattern.finditer(text))
    sections = {}
    for i, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip().rstrip("#").strip().lower()
        start = match.end()
        end = len(text)
        for next_match in matches[i + 1 :]:
            if len(next_match.group(1)) <= level:
                end = next_match.start()
                break
        sections[title] = (start, end)
    return sections


def has_latex(text: str) -> bool:
    patterns = [
        r"\$[^$]+\$",
        r"\$\$[^$]+\$\$",
        r"\\begin\{(equation|align|gather)",
        r"\\frac\{",
        r"\\sum",
        r"\\partial",
        r"\\mathcal",
        r"\\nabla",
    ]
    return any(re.search(p, text) for p in patterns)


def has_shape_notation(text: str) -> bool:
    patterns = [
        r"\[B\s*,",
        r"\[batch",
        r"\[\d+\s*,\s*\d+",
        r"\->\s*\[",
        r"→\s*\[",
        r"(?i)shape\s*[:=]\s*\(",
    ]
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def has_checklist(text: str) -> bool:
    """检查是否包含反思检查清单（至少有 checkbox 标记）"""
    patterns = [
        r"- \[[ x]\]",          # markdown checkbox
        r"(?i)(退化为已知|最坏情况|假设条件|梯度.*流|数值.*稳定|显存|memory)",
    ]
    matches = sum(1 for p in patterns for _ in re.finditer(p, text))
    return matches >= 2


def is_seed_derived(filepath: Path, text: str) -> bool:
    name = filepath.stem.lower()
    text_lower = text[:1000].lower()
    return "seed" in name or "seed" in text_lower or "divergence from seed" in text_lower


def check_proposal(filepath: Path) -> CheckResult:
    result = CheckResult(filepath=str(filepath))

    if not filepath.exists():
        result.passed = False
        result.missing.append(f"File not found: {filepath}")
        return result

    text = filepath.read_text(encoding="utf-8")

    if len(text.strip()) < 100:
        result.passed = False
        result.missing.append("File is nearly empty (< 100 chars)")
        return result

    if filepath.stem.lower().startswith("seed-"):
        result.warnings.append("This is a seed file — skipping formal checks")
        return result

    found_sections = find_sections_in_text(text)
    seed_derived = is_seed_derived(filepath, text)

    for section_name, config in REQUIRED_SECTIONS.items():
        aliases = config["aliases"]
        description = config["description"]

        optional_unless = config.get("optional_unless")
        if optional_unless and optional_unless == "seed" and not seed_derived:
            continue

        section_found = False
        section_content = ""

        for alias in aliases:
            for found_title, (start, end) in found_sections.items():
                if alias in found_title:
                    section_found = True
                    section_content = text[start:end].strip()
                    break
            if section_found:
                break
            if f"**{alias}**" in text.lower():
                section_found = True
                section_content = "x" * MIN_SECTION_CONTENT_LENGTH

        if not section_found:
            result.passed = False
            result.missing.append(f"Missing '{section_name}': {description}")
            continue

        if len(section_content) < MIN_SECTION_CONTENT_LENGTH:
            result.thin_sections.append(
                f"'{section_name}' too brief ({len(section_content)} chars)"
            )

        content_check = config.get("content_check")
        if content_check == "latex" and section_content:
            if not has_latex(section_content):
                result.passed = False
                result.missing.append(
                    f"'{section_name}' contains NO LaTeX. "
                    f"Protocol 1: No Code Without Math."
                )
        elif content_check == "shapes" and section_content:
            if not has_shape_notation(section_content):
                result.passed = False
                result.missing.append(
                    f"'{section_name}' has no tensor shape notation. "
                    f"Protocol 2: explicit [B, C, H, W] required."
                )
        elif content_check == "checklist" and section_content:
            if not has_checklist(section_content):
                result.warnings.append(
                    f"'{section_name}' should include reflection checklist answers "
                    f"(退化检查、最坏情况、假设脆弱性、梯度/数值/显存)"
                )

    return result


def format_report(results: list[CheckResult]) -> str:
    lines = []
    for r in results:
        status = "✅" if r.passed else "❌"
        lines.append(f"\n{status} {r.filepath}")
        for m in r.missing:
            lines.append(f"   ❌ {m}")
        for t in r.thin_sections:
            lines.append(f"   ⚠️  {t}")
        for w in r.warnings:
            lines.append(f"   💡 {w}")
        if r.passed and not r.thin_sections and not r.warnings:
            lines.append("   All required sections present and substantive.")

    all_passed = all(r.passed for r in results)
    lines.append("\n✅ All proposals complete." if all_passed else "\n❌ Some proposals need work.")
    return "\n".join(lines)


def main():
    proposals_dir = Path("docs/proposals")
    if len(sys.argv) > 1:
        files = [Path(f) for f in sys.argv[1:] if f.endswith(".md")]
    elif proposals_dir.exists():
        files = sorted(proposals_dir.glob("*.md"))
    else:
        print(f"No proposals directory found at {proposals_dir}")
        sys.exit(0)

    if not files:
        print("No proposal files to check.")
        sys.exit(0)

    results = [check_proposal(f) for f in files]
    print(format_report(results))

    if any(not r.passed for r in results):
        sys.exit(2)


if __name__ == "__main__":
    main()

