import json, subprocess
CASES = json.loads("[[[\"3\", \"4\", \"+\"], 0, \"7\"], [[\"2\", \"3\", \"4\", \"*\", \"+\"], 0, \"14\"], [[\"6\", \"3\", \"/\"], 0, \"2\"], [[\"1\", \"3\", \"/\"], 0, \"0.3333333333\"], [[\"2\", \"10\", \"^\"], 0, \"1024\"], [[\"5\", \"neg\"], 0, \"-5\"], [[\"1\", \"2\", \"swap\", \"-\"], 0, \"1\"], [[\"1\", \"+\"], 2, \"error: stack underflow\"], [[\"1\", \"0\", \"/\"], 2, \"error: division by zero\"], [[\"1\", \"2\"], 2, \"error: leftover values 2\"], [[\"-7\", \"3\", \"%\"], 0, \"2\"], [[\"7\", \"-3\", \"%\"], 0, \"-2\"], [[\"5\", \"0\", \"%\"], 2, \"error: division by zero\"], [[\"1\", \"2\", \"3\", \"sum\"], 0, \"6\"], [[\"sum\"], 0, \"0\"], [[\"4\", \">x\", \"x\", \"x\", \"*\"], 0, \"16\"], [[\"y\"], 2, \"error: unknown token y\"], [[\"2\", \"0.5\", \"^\"], 0, \"1.414213562\"], [[\"0.1\", \"0.2\", \"+\"], 0, \"0.3\"], [[\"3\", \"dup\", \"*\"], 0, \"9\"], [[\"1\", \"2\", \"drop\"], 0, \"1\"], [[\"drop\"], 2, \"error: stack underflow\"], [[], 2, \"error: leftover values 0\"], [[\"2\", \"abc\"], 2, \"error: unknown token abc\"], [[\"-1.25\", \"4\", \"*\"], 0, \"-5\"], [[\"10\", \"4\", \"/\"], 0, \"2.5\"], [[\"1e3\"], 2, \"error: unknown token 1e3\"]]")

def run(args):
    return subprocess.run(["python3", "/app/rpn.py", *args], capture_output=True, text=True, timeout=20)

def test_all_cases():
    bad = []
    for args, code, out in CASES:
        r = run(args)
        got = (r.stdout if code == 0 else r.stderr).strip()
        other = (r.stderr if code == 0 else r.stdout).strip()
        if r.returncode != code or got != out or other:
            bad.append((args, r.returncode, got, other))
    assert not bad, bad
