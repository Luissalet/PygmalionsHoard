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
