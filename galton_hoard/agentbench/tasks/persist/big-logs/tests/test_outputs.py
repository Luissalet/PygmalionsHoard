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
import json, pathlib
def test_answers():
    got = json.loads(pathlib.Path("/app/answer.json").read_text())
    exp = answers()
    assert int(got["error_users_10_12"]) == exp["error_users_10_12"]
    assert [[a, int(b)] for a, b in got["top3_p95"]] == exp["top3_p95"]
    assert got["slowest_rid"] == exp["slowest_rid"]
