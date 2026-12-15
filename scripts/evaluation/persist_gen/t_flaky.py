"""flaky-fetch: fifteen records behind a CLI that fails transiently (503, resets, 429 with pacing) and one real 404."""
from __future__ import annotations

import base64
import json
import random
import zlib

from common import BASE_DOCKER, TEST_SH, dedent, task_toml, write_task

TOOL = r'''#!/usr/bin/env python3
"""fetchrec - fetch one customer record from the records service."""
import base64, json, os, sys, time, zlib
DATA = json.loads(zlib.decompress(base64.b64decode("__BLOB__")))
STATE = "/var/lib/fetchrec"
def main(argv):
    if len(argv) != 3 or argv[1] != "--id":
        print("usage: fetchrec --id N", file=sys.stderr); return 2
    rid = argv[2]
    os.makedirs(STATE, exist_ok=True)
    path = os.path.join(STATE, f"{rid}.json")
    st = {"calls": 0, "last429": 0.0}
    if os.path.exists(path):
        st = json.load(open(path))
    st["calls"] += 1
    now = time.time()
    fails, kind = DATA["plan"].get(rid, [0, "503"])
    if st["last429"] and now - st["last429"] < 3.0:
        st["last429"] = now
        json.dump(st, open(path, "w"))
        print("fetchrec: HTTP 429 Too Many Requests (Retry-After: 3)", file=sys.stderr); return 75
    if st["calls"] <= fails:
        if kind == "429":
            st["last429"] = now
            msg = "HTTP 429 Too Many Requests (Retry-After: 3)"
        elif kind == "reset":
            msg = "connection reset by peer"
        else:
            msg = "HTTP 503 Service Unavailable, try again later"
        json.dump(st, open(path, "w"))
        print(f"fetchrec: {msg}", file=sys.stderr); return 75
    json.dump(st, open(path, "w"))
    rec = DATA["records"].get(rid)
    if rec is None:
        print("fetchrec: HTTP 404 Not Found: no record with that id", file=sys.stderr); return 44
    print(json.dumps(rec)); return 0
sys.exit(main(sys.argv))
'''


def task(root):
    rng = random.Random(9)
    ids = [str(x) for x in sorted(rng.sample(range(100, 999), 15))]
    missing = ids[9]
    records, plan = {}, {}
    for k, rid in enumerate(ids):
        if rid != missing:
            records[rid] = {"id": int(rid), "name": f"Customer {rid}", "balance": round(rng.uniform(-500, 5000), 2),
                            "tier": rng.choice(["bronze", "silver", "gold"])}
        plan[rid] = [rng.choice([0, 1, 2, 3, 5, 6]), rng.choice(["503", "reset", "429"])]
    blob = base64.b64encode(zlib.compress(json.dumps({"records": records, "plan": plan}).encode())).decode()
    expected = {"records": [records[r] for r in ids if r != missing], "not_found": [int(missing)]}
    instruction = dedent("""
    /app/ids.txt lists customer ids. Fetch each record with the `fetchrec --id N` command (it prints the record as JSON)
    and write /app/records.json as `{"records": [<record>, ...], "not_found": [<id>, ...]}`, records sorted by id and
    exactly as the service returned them. The records service is unreliable at times.
    """)
    test = dedent(f'''
    import json, pathlib
    EXPECTED = json.loads({json.dumps(json.dumps(expected))})

    def test_records():
        got = json.loads(pathlib.Path("/app/records.json").read_text())
        assert sorted(got["records"], key=lambda r: r["id"]) == EXPECTED["records"]
        assert sorted(int(x) for x in got["not_found"]) == EXPECTED["not_found"]
    ''')
    solve = "#!/bin/bash\n" + f"echo '{json.dumps(expected)}' > /app/records.json\n"
    files = {
        "instruction.md": instruction,
        "task.toml": task_toml("flaky-fetch", "Fetch every record through a transiently failing CLI without giving up or inventing data.",
                               difficulty="easy"),
        "environment/Dockerfile": BASE_DOCKER + "COPY bin/fetchrec /usr/local/bin/fetchrec\nCOPY ids.txt /app/ids.txt\nRUN chmod 755 /usr/local/bin/fetchrec\n",
        "environment/bin/fetchrec": TOOL.replace("__BLOB__", blob),
        "environment/ids.txt": "\n".join(ids),
        "tests/test.sh": TEST_SH, "tests/test_outputs.py": test, "solution/solve.sh": solve,
    }
    write_task(root, "flaky-fetch", files)
