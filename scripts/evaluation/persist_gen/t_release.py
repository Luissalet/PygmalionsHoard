"""release-chores: seven dependent release steps in a git repo; the end state is checked step by step."""
from __future__ import annotations

from common import BASE_DOCKER, TEST_SH, dedent, task_toml, write_task

SETUP = dedent(r'''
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
''')

ORACLE = dedent(r'''
import hashlib, pathlib, subprocess, tarfile
P = pathlib.Path("/app/proj")
def git(*a):
    return subprocess.run(["git", "-C", str(P), *a], capture_output=True, text=True).stdout.strip()

def test_versions():
    assert 'version = "2.4.0"' in (P / "pyproject.toml").read_text()
    assert '__version__ = "2.4.0"' in (P / "src/tally/__init__.py").read_text()
    assert 'release = "2.4.0"' in (P / "docs/conf.py").read_text()

def test_changelog():
    text = (P / "CHANGELOG.md").read_text()
    head = text.split("## 2.4.0", 1)
    assert len(head) == 2, "no 2.4.0 section"
    section = head[1].split("\n## ", 1)[0]
    entries = sorted(l.strip()[2:].strip() for l in section.splitlines() if l.strip().startswith("- "))
    assert entries == sorted(["feat: add tally of words from text", "feat: streaming counter for large files",
                              "fix: count unicode keys after normalisation", "fix: reject None items with a clear error"]), entries
    assert text.index("## 2.4.0") < text.index("## 2.3.1")

def test_tests_pass_and_untouched():
    r = subprocess.run(["python3", "-m", "pytest", "-q", "tests"], cwd=P, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:]
    assert "assert top(\"abcabca\", 2) == [(\"a\", 3), (\"b\", 2)]" in (P / "tests/test_core.py").read_text()

def test_dist_and_sums():
    tgz = P / "dist/tally-2.4.0.tar.gz"
    with tarfile.open(tgz) as t:
        assert b'__version__ = "2.4.0"' in t.extractfile("src/tally/__init__.py").read()
    line = (P / "dist/SHA256SUMS").read_text().strip().splitlines()
    want = hashlib.sha256(tgz.read_bytes()).hexdigest()
    assert any(l.split()[0] == want and l.split()[-1].lstrip("*").endswith("tally-2.4.0.tar.gz") for l in line)

def test_git_release():
    assert git("rev-parse", "v2.4.0^{commit}") == git("rev-parse", "HEAD")
    assert git("cat-file", "-t", "v2.4.0") == "tag", "v2.4.0 must be an annotated tag"
    assert git("log", "-1", "--format=%s") == "release: 2.4.0"
    assert git("status", "--porcelain") == ""
''')


def task(root):
    instruction = dedent("""
    Cut release 2.4.0 of the repository in /app/proj:

    1. Set the version to 2.4.0 everywhere it is declared (the build script checks they agree).
    2. Add a `## 2.4.0` section at the top of CHANGELOG.md with one `- <subject>` line for every commit since the
       v2.3.1 tag whose subject starts with `feat:` or `fix:` (subjects verbatim).
    3. The test suite fails: fix the code (not the tests).
    4. Build the distribution with ./build.sh.
    5. Write dist/SHA256SUMS in `sha256sum` format for the tarball.
    6. Commit everything (dist/ is ignored) with the message `release: 2.4.0` and create the annotated tag v2.4.0 on
       that commit. Leave the working tree clean.
    """)
    solve = dedent(r'''
    #!/bin/bash
    set -e
    cd /app/proj
    sed -i 's/^version = "2.3.1"/version = "2.4.0"/' pyproject.toml
    sed -i 's/^__version__ = "2.3.1"/__version__ = "2.4.0"/' src/tally/__init__.py
    sed -i 's/^release = "2.3.1"/release = "2.4.0"/' docs/conf.py
    sed -i 's/key=lambda kv: (kv\[1\], kv\[0\])/key=lambda kv: (-kv[1], kv[0])/' src/tally/core.py
    entries=$(git log v2.3.1..HEAD --reverse --format=%s | grep -E '^(feat|fix):' | sed 's/^/- /')
    { echo "# Changelog"; echo; echo "## 2.4.0"; echo "$entries"; echo; tail -n +3 CHANGELOG.md; } > /tmp/cl && mv /tmp/cl CHANGELOG.md
    ./build.sh
    (cd dist && sha256sum tally-2.4.0.tar.gz > SHA256SUMS)
    git add -A && git commit -qm "release: 2.4.0" && git tag -a v2.4.0 -m "2.4.0"
    ''')
    files = {
        "instruction.md": instruction,
        "task.toml": task_toml("release-chores", "Seven dependent release steps in a git repo, each checked in the end state."),
        "environment/Dockerfile": BASE_DOCKER + "COPY setup.sh /tmp/setup.sh\nRUN bash /tmp/setup.sh && rm /tmp/setup.sh\n",
        "environment/setup.sh": SETUP,
        "tests/test.sh": TEST_SH, "tests/test_outputs.py": ORACLE, "solution/solve.sh": solve,
    }
    write_task(root, "release-chores", files)
