#!/usr/bin/env bash
# scaffold.sh — 初始化项目目录结构
# 用法: chmod +x scaffold.sh && ./scaffold.sh

set -e

dirs=(
    "docs/proposals"
    "docs/reviews"
    "docs/derivations"
    "docs/proofs"
    "docs/experiments"
    "docs/comparisons"
    "experiments"
    "src"
    "tests/test_gradients"
    "tests/test_shapes"
    "tests/numerical"
    "scripts"
)

for d in "${dirs[@]}"; do
    mkdir -p "$d"
    echo "Created $d/"
done

# 初始化空文件
touch docs/references.md

cat > docs/decision-log.md << 'EOF'
# Decision Log

记录关键研究决策及其理由。最新的在最上面。

---
EOF

cat > docs/references.md << 'EOF'
# References

研究过程中发现的相关文献。由 proposer agent 维护。

---
EOF

echo ""
echo "✅ Project scaffold created."
echo ""
echo "Next steps:"
echo "  1. Copy CLAUDE.md to project root"
echo "  2. Copy .claude/agents/*.md to .claude/agents/"
echo "  3. Copy scripts/*.py to scripts/"
echo "  4. Enable agent teams: export CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1"
echo "  5. Start Claude Code and begin research"
