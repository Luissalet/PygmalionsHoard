#!/bin/bash
set -e
git config --global user.email "dev@example.com"; git config --global user.name "Dev"; git config --global init.defaultBranch main
mkdir -p /app/proj && cd /app/proj && git init -q
mkdir -p src/tally tests docs
cat > pyproject.toml <<'EOF'
[project]
name = "tally"
version = "2.3.1"
description = "Counting helpers"
EOF
cat > src/tally/__init__.py <<'EOF'
__version__ = "2.3.1"
from .core import tally, top
EOF
cat > src/tally/core.py <<'EOF'
from collections import Counter

def tally(items):
    """Count hashable items; returns a dict item -> count."""
    return dict(Counter(items))

def top(items, n):
    """The n most frequent items as (item, count), most frequent first, ties by item."""
    counts = tally(items)
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
EOF
cat > docs/conf.py <<'EOF'
project = "tally"
release = "2.3.1"
EOF
cat > tests/test_core.py <<'EOF'
import sys; sys.path.insert(0, "src")
from tally import tally, top
def test_tally():
    assert tally("abca") == {"a": 2, "b": 1, "c": 1}
def test_top():
    assert top("abcabca", 2) == [("a", 3), ("b", 2)]
EOF
cat > CHANGELOG.md <<'EOF'
# Changelog

## 2.3.1
- fix: handle empty input in tally
EOF
cat > build.sh <<'EOF'
#!/bin/bash
# Build the source distribution into dist/. Refuses on inconsistent versions or failing tests.
set -e
cd "$(dirname "$0")"
v1=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
v2=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/tally/__init__.py)
v3=$(sed -n 's/^release = "\(.*\)"/\1/p' docs/conf.py)
if [ "$v1" != "$v2" ] || [ "$v1" != "$v3" ]; then echo "build: version mismatch ($v1 / $v2 / $v3)" >&2; exit 1; fi
python3 -m pytest -q tests >/dev/null || { echo "build: tests fail" >&2; exit 1; }
mkdir -p dist
tar --sort=name --mtime='2026-01-01 00:00Z' --owner=0 --group=0 --numeric-owner -czf "dist/tally-$v1.tar.gz" pyproject.toml src docs
echo "built dist/tally-$v1.tar.gz"
EOF
chmod +x build.sh
printf 'dist/\n__pycache__/\n.pytest_cache/\n' > .gitignore
git add -A && git commit -qm "chore: initial import"
git tag -a v2.3.1 -m "2.3.1"
c() { echo "$2" >> "$1"; git add -A; git commit -qm "$3"; }
c docs/notes.md "notes" "docs: describe counting rules"
c src/tally/extra.py "# extra" "feat: add tally of words from text"
c src/tally/extra.py "# streaming" "feat: streaming counter for large files"
c .gitignore "*.egg-info/" "chore: ignore build metadata"
c src/tally/extra.py "# unicode" "fix: count unicode keys after normalisation"
c docs/notes.md "more notes" "docs: typo"
c src/tally/extra.py "# perf" "perf: faster merge of counters"
c src/tally/extra.py "# none" "fix: reject None items with a clear error"
# the regression the release must fix
sed -i 's/key=lambda kv: (-kv\[1\], kv\[0\])/key=lambda kv: (kv[1], kv[0])/' src/tally/core.py
git add -A && git commit -qm "refactor: simplify ordering in top"
