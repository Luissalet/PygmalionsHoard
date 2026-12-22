"""The changes a delivery cites, read from the local repositories with one ``git log`` per repository (read-only, bounded).

A delivery cites commits by hash. History can have been rewritten since (author clean-ups), so a hash that is gone is looked up in the
``filter-repo`` commit map of each repository. The result is a cache (``diffs.jsonl.gz``) that the dataset is built from; it never leaves
the data folder.
"""

from __future__ import annotations

import bisect
import gzip
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

FILE_CHARS, COMMIT_CHARS, LINE_BYTES = 14_000, 90_000, 2000
FLAGS = (0x08000000 | 0x00004000) if sys.platform == "win32" else 0          # no window, below normal priority
SKIP = ("static/**", "dist/**", "package-lock.json", "*.lock", "*.min.js", "*.map", "*.svg", "*.jsonl", "hoard_link/**", "vendor/**", "node_modules/**")
FORMAT = "--format=%x01%H%x02%P%x02%at%x02%ct%x02%B%x03"


def _git(repo: Path, args: list[str], data: str) -> str:
    done = subprocess.run(["git", *args], input=data.encode(), cwd=repo, capture_output=True, creationflags=FLAGS)
    return done.stdout.decode("utf-8", "replace")


def _existing(repo: Path, hashes: Iterable[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    listing = "".join(f"{h} {h}\n" for h in sorted(hashes))
    for line in _git(repo, ["cat-file", "--batch-check=%(objectname) %(objecttype) %(rest)"], listing).splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == "commit":
            out[parts[2]] = parts[0]
    return out


def _rewritten(repo: Path, hashes: Iterable[str]) -> dict[str, str]:
    """Hashes of before a history rewrite, translated with the map ``git filter-repo`` leaves behind."""
    path = repo / ".git" / "filter-repo" / "commit-map"
    if not path.is_file():
        return {}
    pairs = sorted((x[0], x[1]) for x in (line.split() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[1:]) if len(x) >= 2)
    old = [p[0] for p in pairs]
    out = {}
    for h in hashes:
        i = bisect.bisect_left(old, h)
        if i < len(old) and old[i].startswith(h) and set(pairs[i][1]) != {"0"}:
            out[h] = pairs[i][1]
    alive = _existing(repo, set(out.values()))
    return {h: new for h, new in out.items() if new in alive}


def read_commits(repo: Path, hashes: list[str]) -> dict[str, dict[str, Any]]:
    """``{hash: {msg, num: [[added, removed, path]], patch, parents, at, ct}}`` with the patch bounded per file and per commit."""
    data: dict[str, dict[str, Any]] = {}
    tails = (["--numstat"], ["-p", "-U3", "--no-ext-diff", "--no-textconv", "--", ".", *[f":(exclude,glob)**/{x}" for x in SKIP]])
    for patch, extra in enumerate(tails):
        proc = subprocess.Popen(["git", "-c", "core.quotepath=false", "-c", "core.fsmonitor=false", "log", "--no-walk=unsorted", "--stdin", "--first-parent", "-m", "-M",
                                 FORMAT, *extra], cwd=repo, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=FLAGS)
        assert proc.stdin and proc.stdout

        def feed(pipe: Any = proc.stdin) -> None:
            pipe.write("".join(h + "\n" for h in hashes).encode())
            pipe.close()

        writer = threading.Thread(target=feed, name="pygmalion-git-feed", daemon=True)
        writer.start()
        current: Optional[dict[str, Any]] = None
        size = in_file = 0
        for raw in proc.stdout:
            if raw.startswith(b"\x01"):
                head = raw
                while b"\x03" not in head:
                    more = proc.stdout.readline()
                    if not more:
                        break
                    head += more
                h, parents, at, ct, message = head[1:].split(b"\x03")[0].decode("utf-8", "replace").split("\x02", 4)
                current = data.setdefault(h, {"h": h, "parents": len(parents.split()), "at": int(at or 0), "ct": int(ct or 0), "msg": message.strip()[:4000],
                                              "num": [], "patch": []})
                size = in_file = 0
                continue
            if current is None:
                continue
            line = raw[:LINE_BYTES].decode("utf-8", "replace").rstrip("\r\n")
            if not patch:
                cells = line.split("\t")
                if len(cells) == 3 and len(current["num"]) < 400:
                    current["num"].append(cells)
                continue
            if line.startswith("diff --git "):
                in_file = 0
            in_file += len(line) + 1
            if in_file > FILE_CHARS:
                continue
            size += len(line) + 1
            if size <= COMMIT_CHARS:
                current["patch"].append(line)
            else:
                current["cut"] = True
        proc.wait()
        writer.join(5)
    for row in data.values():
        row["patch"] = "\n".join(row["patch"])
    return data


def find(wanted: Iterable[str], repos: list[Path], *, note: Callable[[str], None] = lambda _t: None) -> Iterable[dict[str, Any]]:
    """The commits of ``wanted`` that some repository knows, each with the hash it was asked by (``ref``); it stops when none is left."""
    left = set(wanted)
    for way in (_existing, _rewritten):
        for repo in repos:
            if not left:
                return
            got = way(repo, left)
            if not got:
                continue
            rows = read_commits(repo, sorted(set(got.values())))
            for ref, full in got.items():
                if full in rows:
                    left.discard(ref)
                    yield {**rows[full], "ref": ref, "repo": repo.name, **({"rewritten": True} if way is _rewritten else {})}
            note(f"{repo.name}: {len(got)}")


def collect(wanted: Iterable[str], repos: list[Path], out: Path, *, note: Callable[[str], None] = lambda _t: None) -> dict[str, Any]:
    """Write the cache for the hashes that are not in it yet. Returns how many are there and how many no repository knows."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    left = set(wanted)
    total = len(left)
    left -= {row["ref"] for row in read_cache(out)}
    found: dict[str, int] = {}
    started = time.monotonic()
    with gzip.open(out, "at", encoding="utf-8", compresslevel=3) as handle:
        for row in find(left, repos, note=note):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            found[row["repo"]] = found.get(row["repo"], 0) + 1
    return {"cited": total, "missing": len(left) - sum(found.values()), "found": found, "seconds": round(time.monotonic() - started, 1), "path": str(out)}


def read_cache(path: Path) -> Iterable[dict[str, Any]]:
    if not Path(path).is_file():
        return
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def attach(records: list[dict[str, Any]], paths: Iterable[Path], known: Iterable[dict[str, Any]] = ()) -> int:
    """Give every record its ``changes`` (list of commits), from the caches and from ``known`` rows. Returns how many records have at least one."""
    need = {h for r in records for h in r["commits"]}
    rows: dict[str, dict[str, Any]] = {row["ref"]: row for row in known}
    for path in paths:
        for row in read_cache(path):
            if row["ref"] in need:
                rows[row["ref"]] = row
    covered = 0
    for r in records:
        seen: set[str] = set()
        r["changes"] = []
        for h in r["commits"]:
            row = rows.get(h)
            if row and row["h"] not in seen:
                seen.add(row["h"])
                r["changes"].append(row)
        covered += bool(r["changes"])
    return covered
