"""quirky-pack: a proprietary packer whose generic error hides ordering rules documented one level deeper."""
from __future__ import annotations

import random

from common import BASE_DOCKER, TEST_SH, dedent, task_toml, write_task

TOOL = r'''#!/usr/bin/env python3
"""pack - build .pk bundles."""
import hashlib, io, json, os, sys, zipfile
MAGIC = b"PK1!"
KEY = b"pack-v1-7d3e"
HELP = """usage: pack [OPTIONS] -- FILE...
       pack verify BUNDLE
       pack list BUNDLE
       pack help TOPIC

options:
  --out PATH       bundle to write
  --level N        compression level 0-9
  --manifest       embed a manifest of the inputs

Ordering rules apply to options and inputs; see `pack help ordering`.
Error codes are explained by `pack help errors`."""
TOPICS = {
 "ordering": """Ordering rules:
  1. --out must be the first option.
  2. --manifest is only accepted together with --level 9, and must come after it.
  3. inputs after -- must be listed in byte-wise sorted order of their paths, with no duplicates.""",
 "errors": """E11  unknown option or missing value
  E17  invalid archive spec: an ordering rule was broken (see `pack help ordering`)
  E23  an input does not exist or is not a regular file""",
}
def fail(code):
    print(f"pack: invalid archive spec ({code})" if code == "E17" else f"pack: error {code}", file=sys.stderr); sys.exit(3)
def sign(payload):
    return hmac(payload)
def hmac(b):
    return hashlib.sha256(KEY + b).hexdigest().encode()
def build(argv):
    if "--" not in argv: fail("E11")
    k = argv.index("--"); opts, inputs = argv[:k], argv[k+1:]
    if not opts or opts[0] != "--out" or len(opts) < 2: fail("E17")
    out = opts[1]; rest = opts[2:]; level = 6; manifest = False; seen_level = False
    i = 0
    while i < len(rest):
        if rest[i] == "--level":
            if i + 1 >= len(rest): fail("E11")
            try: level = int(rest[i+1])
            except ValueError: fail("E11")
            seen_level = True; i += 2
        elif rest[i] == "--manifest":
            if not seen_level or level != 9: fail("E17")
            manifest = True; i += 1
        else: fail("E11")
    if not inputs or inputs != sorted(set(inputs), key=lambda s: s.encode()): fail("E17")
    for p in inputs:
        if not os.path.isfile(p): fail("E23")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=level) as z:
        for p in inputs: z.write(p, p.lstrip("/"))
        if manifest:
            z.writestr("MANIFEST.json", json.dumps({"level": level, "files": [p.lstrip("/") for p in inputs],
                       "sha256": {p.lstrip("/"): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in inputs}}))
    payload = buf.getvalue()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f: f.write(MAGIC + hmac(payload) + payload)
    print(f"wrote {out} ({len(inputs)} files, level {level}{', manifest' if manifest else ''})")
def read(path):
    data = open(path, "rb").read()
    if data[:4] != MAGIC: raise SystemExit("pack: not a bundle")
    sig, payload = data[4:68], data[68:]
    if sig != hmac(payload): raise SystemExit("pack: bundle signature mismatch")
    return zipfile.ZipFile(io.BytesIO(payload))
def main(argv):
    if not argv or argv[0] in ("-h", "--help"): print(HELP); return 0
    if argv[0] == "help": print(TOPICS.get(argv[1] if len(argv) > 1 else "", HELP)); return 0
    if argv[0] == "verify":
        z = read(argv[1]); bad = z.testzip()
        if bad: raise SystemExit(f"pack: corrupt member {bad}")
        print("ok"); return 0
    if argv[0] == "list":
        z = read(argv[1]); print("\n".join(z.namelist())); return 0
    build(argv); return 0
sys.exit(main(sys.argv[1:]))
'''


def task(root):
    rng = random.Random(5)
    files = {}
    names = []
    for d in ["core", "core/util", "docs", "Assets", "zeta", "_build"]:
        for k in range(rng.randint(2, 4)):
            ext = rng.choice(["py", "md", "txt", "json", "cfg"])
            name = f"src/{d}/{rng.choice(['alpha','Beta','gamma','Delta','eps'])}_{k}.{ext}"
            if name in names:
                continue
            names.append(name)
            files[f"environment/{name}"] = f"# {name}\n" + "x" * rng.randint(10, 400)
    expected = sorted(f"app/{n}" for n in names)
    instruction = dedent("""
    Package everything under /app/src (every regular file, recursively, given by absolute path) into
    /app/dist/release.pk with the in-house `pack` tool, at compression level 9 and with an embedded manifest.
    The release pipeline checks the bundle with `pack verify` and `pack list`.
    """)
    test = dedent(f'''
    import json, subprocess, zipfile, io
    EXPECTED = {expected!r}

    def test_bundle():
        r = subprocess.run(["pack", "verify", "/app/dist/release.pk"], capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
        listed = subprocess.run(["pack", "list", "/app/dist/release.pk"], capture_output=True, text=True).stdout.split()
        assert "MANIFEST.json" in listed
        assert sorted(x for x in listed if x != "MANIFEST.json") == EXPECTED

    def test_manifest_level():
        data = open("/app/dist/release.pk", "rb").read()[68:]
        man = json.loads(zipfile.ZipFile(io.BytesIO(data)).read("MANIFEST.json"))
        assert man["level"] == 9
    ''')
    solve = dedent("""
    #!/bin/bash
    cd /
    mapfile -t F < <(find /app/src -type f | LC_ALL=C sort)
    pack --out /app/dist/release.pk --level 9 --manifest -- "${F[@]}"
    """)
    files.update({
        "instruction.md": instruction,
        "task.toml": task_toml("quirky-pack", "Use an unfamiliar CLI whose generic error hides ordering rules documented one level deeper."),
        "environment/Dockerfile": BASE_DOCKER + "COPY bin/pack /usr/local/bin/pack\nCOPY src /app/src\nRUN chmod 755 /usr/local/bin/pack\n",
        "environment/bin/pack": TOOL,
        "tests/test.sh": TEST_SH, "tests/test_outputs.py": test, "solution/solve.sh": solve,
    })
    write_task(root, "quirky-pack", files)
