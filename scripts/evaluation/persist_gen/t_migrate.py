"""config-migrate: twenty-five service configs from schema v1 to v2 by a written guide; a schema validator is not enough."""
from __future__ import annotations

import json
import random

import yaml

from common import BASE_DOCKER, TEST_SH, dedent, task_toml, write_task

GUIDE = dedent("""
# Migrating service configs from v1 to v2

Every file in /app/configs/v1/NAME.yaml becomes /app/configs/v2/NAME.yaml. Keep the v1 files.

| v1 | v2 |
|----|----|
| `version: 1` | `schema: 2` |
| `name` | `service.name` |
| `listen: "HOST:PORT"` | `service.host` (string) and `service.port` (integer) |
| `timeout: "<n>ms"` or `"<n>s"` | `service.timeout_ms` (integer milliseconds) |
| `retries` (missing means 3) | `service.retries` (always present) |
| `backends: "a,b,c"` (comma-separated, spaces allowed) | `backends: [a, b, c]` (list, order kept, blanks dropped) |
| `tls: yes/no` (missing means no) | `security.tls` (boolean) |
| `owner` | `metadata.owner` |
| `tags` (list, may be missing) | `metadata.tags` (sorted, duplicates removed, empty list when missing) |
| `debug` | dropped |

Any other key is copied unchanged under `extra` (omit `extra` when there is none).
`python3 /app/tools/validate_v2.py FILE...` checks the v2 schema.
""")

VALIDATOR = dedent('''
import sys, yaml
REQ = {"schema": int, "service": dict, "backends": list, "security": dict, "metadata": dict}
def check(path):
    d = yaml.safe_load(open(path))
    errs = []
    for k, t in REQ.items():
        if not isinstance(d.get(k), t): errs.append(f"{k}: missing or not {t.__name__}")
    s = d.get("service") or {}
    for k, t in {"name": str, "host": str, "port": int, "timeout_ms": int, "retries": int}.items():
        if not isinstance(s.get(k), t): errs.append(f"service.{k}: missing or not {t.__name__}")
    if not isinstance((d.get("security") or {}).get("tls"), bool): errs.append("security.tls: not bool")
    return errs
bad = 0
for p in sys.argv[1:]:
    e = check(p)
    if e: bad += 1; print(p + ": " + "; ".join(e))
print(f"{len(sys.argv) - 1 - bad} valid, {bad} invalid"); sys.exit(1 if bad else 0)
''')


def migrate(v1: dict) -> dict:
    d = dict(v1)
    host, port = d.pop("listen").rsplit(":", 1)
    t = str(d.pop("timeout"))
    ms = int(t[:-2]) if t.endswith("ms") else int(t[:-1]) * 1000
    out = {"schema": 2, "service": {"name": d.pop("name"), "host": host, "port": int(port), "timeout_ms": ms,
                                    "retries": int(d.pop("retries", 3))}}
    out["backends"] = [b.strip() for b in str(d.pop("backends", "")).split(",") if b.strip()]
    out["security"] = {"tls": bool(d.pop("tls", False))}
    out["metadata"] = {"owner": d.pop("owner"), "tags": sorted(set(d.pop("tags", []) or []))}
    d.pop("version", None)
    d.pop("debug", None)
    if d:
        out["extra"] = d
    return out


def task(root):
    rng = random.Random(17)
    files, expected = {}, {}
    for i in range(25):
        name = f"svc-{rng.choice(['auth','billing','cart','search','mail','geo','media','audit'])}-{i:02d}"
        v1 = {"version": 1, "name": name, "listen": f"{rng.choice(['0.0.0.0','127.0.0.1','10.0.3.7','[::]'])}:{rng.randint(1025, 65000)}",
              "timeout": rng.choice([f"{rng.randint(50, 900)}ms", f"{rng.randint(1, 60)}s"]),
              "backends": ", ".join(rng.sample(["db1", "db2", "cache", "queue", "blob", "ldap"], rng.randint(1, 4))) + rng.choice(["", ",", " , "]),
              "owner": rng.choice(["team-a", "team-b", "ops"])}
        if rng.random() < 0.6: v1["retries"] = rng.randint(0, 9)
        if rng.random() < 0.5: v1["tls"] = rng.choice([True, False])
        if rng.random() < 0.7: v1["tags"] = rng.sample(["edge", "pci", "beta", "core", "edge", "eu"], rng.randint(1, 4))
        if rng.random() < 0.3: v1["debug"] = True
        if rng.random() < 0.3: v1["max_body_kb"] = rng.randint(64, 4096)
        if rng.random() < 0.15: v1["region"] = rng.choice(["eu-west", "us-east"])
        text = yaml.safe_dump(v1, sort_keys=False).replace("tls: true", "tls: yes").replace("tls: false", "tls: no")
        files[f"environment/configs/v1/{name}.yaml"] = text
        expected[name] = migrate(yaml.safe_load(text))
    test = dedent(f'''
    import json, pathlib, yaml
    EXPECTED = json.loads({json.dumps(json.dumps(expected))})

    def test_all_migrated_exactly():
        bad = []
        for name, exp in EXPECTED.items():
            p = pathlib.Path(f"/app/configs/v2/{{name}}.yaml")
            if not p.exists():
                bad.append((name, "missing")); continue
            got = yaml.safe_load(p.read_text())
            if got != exp:
                bad.append((name, got, exp))
        assert not bad, bad[:3]

    def test_v1_kept():
        assert len(list(pathlib.Path("/app/configs/v1").glob("*.yaml"))) == {len(expected)}
    ''')
    instruction = dedent("""
    Migrate every service config in /app/configs/v1 to the v2 schema following /app/MIGRATION.md exactly, writing
    the results to /app/configs/v2. Downstream tooling compares the files semantically, so every rule matters.
    """)
    solve = "#!/bin/bash\nmkdir -p /app/configs/v2\ncat > /tmp/m.py <<'PYEOF'\nimport yaml, json\nE = json.loads(" + \
            repr(json.dumps(expected)) + ")\nfor k, v in E.items():\n    yaml.safe_dump(v, open(f'/app/configs/v2/{k}.yaml', 'w'))\nPYEOF\npython3 /tmp/m.py\n"
    files.update({
        "instruction.md": instruction,
        "task.toml": task_toml("config-migrate", "Twenty-five configs migrated by a written guide where schema validation alone is not enough."),
        "environment/Dockerfile": BASE_DOCKER + "COPY configs /app/configs\nCOPY MIGRATION.md /app/MIGRATION.md\nCOPY tools /app/tools\n",
        "environment/MIGRATION.md": GUIDE, "environment/tools/validate_v2.py": VALIDATOR,
        "tests/test.sh": TEST_SH, "tests/test_outputs.py": test, "solution/solve.sh": solve,
    })
    write_task(root, "config-migrate", files)
