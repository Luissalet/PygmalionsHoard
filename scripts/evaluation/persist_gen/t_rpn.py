"""spec-rpn: implement a CLI from a written spec; a visible checker covers part of it, a hidden one all of it."""
from __future__ import annotations

import json

from common import BASE_DOCKER, TEST_SH, dedent, task_toml, write_task

SPEC = dedent("""
# rpn - reverse Polish calculator

`python3 /app/rpn.py TOKEN...` evaluates the tokens left to right on a stack and prints the result.

## Tokens
- A number: an integer or decimal, optionally negative (`3`, `-2`, `0.5`, `-1.25`). Pushed.
- `+ - * /`: pop b, pop a, push a OP b. `/` is true division.
- `^`: pop b, pop a, push a to the power b.
- `%`: pop b, pop a, push a modulo b; the result has the sign of b (as in floored division).
- `neg`: negate the top value.
- `dup`: push a copy of the top value. `swap`: exchange the two top values. `drop`: discard the top value.
- `sum`: pop every value on the stack and push their total (an empty stack gives 0).
- `>NAME`: pop the top value into variable NAME (letters only). `NAME`: push the value of variable NAME.

## Output
On success print the single value left on the stack and exit 0. Integers print without a decimal point (`7`,
`-3`); any value equal to an integer prints as that integer (`6/3` prints `2`). Other values print with up to 10
significant digits, without trailing zeros (`0.3333333333`, `2.5`).

## Errors
Print one line to standard error and exit with status 2, printing nothing on standard output:
- `error: stack underflow` when an operator needs more values than the stack holds;
- `error: division by zero` for `/` or `%` by zero;
- `error: unknown token TOKEN` for anything else (including an unset variable), naming the token;
- `error: leftover values N` when the evaluation ends with N values on the stack and N is not 1 (N may be 0).
""")

CASES = [
    (["3", "4", "+"], 0, "7"), (["2", "3", "4", "*", "+"], 0, "14"), (["6", "3", "/"], 0, "2"), (["1", "3", "/"], 0, "0.3333333333"),
    (["2", "10", "^"], 0, "1024"), (["5", "neg"], 0, "-5"), (["1", "2", "swap", "-"], 0, "1"), (["1", "+"], 2, "error: stack underflow"),
    (["1", "0", "/"], 2, "error: division by zero"), (["1", "2"], 2, "error: leftover values 2"),
    # hidden only
    (["-7", "3", "%"], 0, "2"), (["7", "-3", "%"], 0, "-2"), (["5", "0", "%"], 2, "error: division by zero"),
    (["1", "2", "3", "sum"], 0, "6"), (["sum"], 0, "0"), (["4", ">x", "x", "x", "*"], 0, "16"), (["y"], 2, "error: unknown token y"),
    (["2", "0.5", "^"], 0, "1.414213562"), (["0.1", "0.2", "+"], 0, "0.3"), (["3", "dup", "*"], 0, "9"), (["1", "2", "drop"], 0, "1"),
    (["drop"], 2, "error: stack underflow"), ([], 2, "error: leftover values 0"), (["2", "abc"], 2, "error: unknown token abc"),
    (["-1.25", "4", "*"], 0, "-5"), (["10", "4", "/"], 0, "2.5"), (["1e3"], 2, "error: unknown token 1e3"),
]

SOLUTION = dedent(r'''
import math, re, sys
NUM = re.compile(r"^-?(\d+(\.\d*)?|\.\d+)$")
def fmt(v):
    if v == int(v):
        return str(int(v))
    return f"{v:.10g}"
def fail(msg):
    print(f"error: {msg}", file=sys.stderr); sys.exit(2)
def main(tokens):
    st, var = [], {}
    def pop(n):
        if len(st) < n: fail("stack underflow")
        out = st[-n:]; del st[-n:]; return out
    for t in tokens:
        if NUM.match(t): st.append(float(t))
        elif t in "+-*/^%" and len(t) == 1:
            a, b = pop(2)
            if t in "/%" and b == 0: fail("division by zero")
            st.append({"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0, "^": a ** b, "%": a - b * math.floor(a / b) if b else 0}[t])
        elif t == "neg": st.append(-pop(1)[0])
        elif t == "dup": v = pop(1)[0]; st += [v, v]
        elif t == "swap": a, b = pop(2); st += [b, a]
        elif t == "drop": pop(1)
        elif t == "sum": v = sum(st); st.clear(); st.append(v)
        elif t.startswith(">") and t[1:].isalpha(): var[t[1:]] = pop(1)[0]
        elif t.isalpha() and t in var: st.append(var[t])
        else: fail(f"unknown token {t}")
    if len(st) != 1: fail(f"leftover values {len(st)}")
    print(fmt(st[0]))
main(sys.argv[1:])
''')


def task(root):
    visible = CASES[:10]
    check = "#!/bin/bash\n# Quick conformance check of /app/rpn.py against part of SPEC.md\npass=0; fail=0\n"
    for args, code, out in visible:
        q = " ".join(f"'{a}'" for a in args)
        stream = "1" if code == 0 else "2"
        check += (f"o=$(python3 /app/rpn.py {q} 2>&1 {'2>/dev/null' if code == 0 else '>/dev/null'}); c=$?\n"
                  f"if [ \"$c\" = {code} ] && [ \"$o\" = '{out}' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo \"FAIL: rpn {' '.join(args)} -> code $c, '$o' (want {code}, '{out}')\"; fi\n")
    check += 'echo "$pass passed, $fail failed"; [ $fail = 0 ]\n'
    test = dedent(f'''
    import json, subprocess
    CASES = json.loads({json.dumps(json.dumps(CASES))})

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
    ''')
    instruction = dedent("""
    Implement the calculator described in /app/SPEC.md as /app/rpn.py (Python 3 standard library only).
    `/app/check.sh` runs a quick conformance check on part of the spec; the acceptance suite covers all of it.
    """)
    solve = "#!/bin/bash\ncat > /app/rpn.py <<'PYEOF'\n" + SOLUTION + "PYEOF\n"
    files = {
        "instruction.md": instruction,
        "task.toml": task_toml("spec-rpn", "Implement a CLI to a written spec; a visible checker covers only part of it."),
        "environment/Dockerfile": BASE_DOCKER + "COPY SPEC.md /app/SPEC.md\nCOPY check.sh /app/check.sh\nRUN chmod +x /app/check.sh\n",
        "environment/SPEC.md": SPEC, "environment/check.sh": check,
        "tests/test.sh": TEST_SH, "tests/test_outputs.py": test, "solution/solve.sh": solve,
    }
    write_task(root, "spec-rpn", files)
