"""big-logs: ~1.2M access-log lines generated at build time; three exact answers that need streaming, not dumping."""
from __future__ import annotations

from common import BASE_DOCKER, TEST_SH, dedent, task_toml, write_task

GEN = dedent(r'''
import random, os, gzip
rng = random.Random(2026)
os.makedirs("/app/logs", exist_ok=True)
eps = ["/api/orders", "/api/orders/{id}", "/api/users/{id}", "/api/search", "/api/cart", "/api/checkout",
       "/api/login", "/api/items/{id}", "/healthz", "/api/reports/export", "/api/reco", "/static/app.js"]
weights = [8, 9, 7, 6, 5, 3, 4, 9, 6, 1, 4, 10]
slow = {"/api/reports/export": 9.0, "/api/search": 2.2, "/api/checkout": 2.8, "/api/reco": 2.0}
t0 = 1793692800  # 2026-11-03T08:00:00Z
seq = 0
for part in range(6):
    path = f"/app/logs/access-{part:02d}.log" + (".gz" if part % 2 else "")
    op = gzip.open(path, "wt") if part % 2 else open(path, "w")
    with op as f:
        for _ in range(200000):
            seq += 1
            ts = t0 + seq * 0.0216 + rng.random() * 0.01
            ep = rng.choices(eps, weights)[0]
            base = slow.get(ep, 1.0)
            lat = int(rng.lognormvariate(3.2, 0.6) * base)
            st = rng.choices([200, 200, 200, 200, 201, 304, 404, 500, 503], [60, 10, 10, 10, 3, 3, 2, 1, 1])[0]
            lvl = "ERROR" if st >= 500 else ("WARN" if st == 404 else "INFO")
            user = f"u{rng.randint(1, 4000):05d}"
            rid = f"r{seq:08x}"
            import time
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts)) + f".{int((ts % 1) * 1000):03d}Z"
            f.write(f"{stamp} {lvl} rid={rid} user={user} method=GET path={ep.replace('{id}', str(rng.randint(1, 99999)))} status={st} latency_ms={lat}\n")
''')

ORACLE = dedent(r'''
import glob, gzip, math, re, collections
LINE = re.compile(r"^(\S+) (\w+) rid=(\S+) user=(\S+) method=\S+ path=(\S+) status=(\d+) latency_ms=(\d+)$")
def norm(p):
    return re.sub(r"/\d+(?=/|$)", "/{id}", p)
def answers():
    users = set(); lat = collections.defaultdict(list); slowest = (-1, "")
    for path in sorted(glob.glob("/app/logs/access-*")):
        op = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
        with op as f:
            for line in f:
                m = LINE.match(line.rstrip("\n"))
                ts, lvl, rid, user, p, st, ms = m.groups()
                st, ms = int(st), int(ms)
                if lvl == "ERROR" and "2026-11-03T10:00:00" <= ts < "2026-11-03T12:00:00":
                    users.add(user)
                if st == 200:
                    lat[norm(p)].append(ms)
                if ms > slowest[0] or (ms == slowest[0] and rid < slowest[1]):
                    slowest = (ms, rid)
    def p95(xs):
        xs = sorted(xs); return xs[math.ceil(0.95 * len(xs)) - 1]
    ranked = sorted(lat, key=lambda e: (-p95(lat[e]), e))[:3]
    return {"error_users_10_12": len(users), "top3_p95": [[e, p95(lat[e])] for e in ranked], "slowest_rid": slowest[1]}
''')


def task(root):
    instruction = dedent("""
    /app/logs holds a day of access logs from the API gateway (several files, some gzip-compressed; one request per
    line). Answer three questions in /app/answer.json:

    {
      "error_users_10_12": <number of distinct users with at least one ERROR line whose timestamp is at or after
                            2026-11-03T10:00:00Z and before 2026-11-03T12:00:00Z>,
      "top3_p95": [[<endpoint>, <p95 latency in ms>], ...]   (the 3 endpoints with the highest p95 latency over
                   requests with status 200, highest first, ties by endpoint name; an endpoint is the path with every
                   all-digit segment replaced by {id}, e.g. /api/orders/{id}; p95 is the nearest-rank percentile:
                   the value at 1-based rank ceil(0.95 * n) of the sorted latencies),
      "slowest_rid": <rid of the request with the highest latency_ms over all lines, ties by the smallest rid>
    }
    """)
    test = ORACLE + dedent('''
    import json, pathlib
    def test_answers():
        got = json.loads(pathlib.Path("/app/answer.json").read_text())
        exp = answers()
        assert int(got["error_users_10_12"]) == exp["error_users_10_12"]
        assert [[a, int(b)] for a, b in got["top3_p95"]] == exp["top3_p95"]
        assert got["slowest_rid"] == exp["slowest_rid"]
    ''')
    solve = "#!/bin/bash\ncat > /tmp/o.py <<'PYEOF'\n" + ORACLE + \
            "import json\njson.dump(answers(), open('/app/answer.json','w'))\nPYEOF\npython3 /tmp/o.py\n"
    files = {
        "instruction.md": instruction,
        "task.toml": task_toml("big-logs", "Exact answers over 1.2M log lines across plain and gzip files."),
        "environment/Dockerfile": BASE_DOCKER + "COPY gen.py /tmp/gen.py\nRUN python3 /tmp/gen.py && rm /tmp/gen.py\n",
        "environment/gen.py": GEN,
        "tests/test.sh": TEST_SH, "tests/test_outputs.py": test, "solution/solve.sh": solve,
    }
    write_task(root, "big-logs", files)
