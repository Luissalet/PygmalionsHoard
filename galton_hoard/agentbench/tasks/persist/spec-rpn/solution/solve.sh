#!/bin/bash
cat > /app/rpn.py <<'PYEOF'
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
PYEOF
