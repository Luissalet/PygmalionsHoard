import json, subprocess, zipfile, io
EXPECTED = ['app/src/Assets/Beta_1.md', 'app/src/Assets/alpha_0.py', 'app/src/_build/Delta_0.txt', 'app/src/_build/gamma_1.md', 'app/src/core/alpha_1.cfg', 'app/src/core/alpha_2.md', 'app/src/core/gamma_0.txt', 'app/src/core/gamma_3.py', 'app/src/core/util/Beta_1.cfg', 'app/src/core/util/eps_0.json', 'app/src/docs/Beta_2.py', 'app/src/docs/Delta_0.md', 'app/src/docs/Delta_1.md', 'app/src/docs/Delta_3.cfg', 'app/src/zeta/Beta_0.txt', 'app/src/zeta/Beta_1.md', 'app/src/zeta/Delta_2.md']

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
