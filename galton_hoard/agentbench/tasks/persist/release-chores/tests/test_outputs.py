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
