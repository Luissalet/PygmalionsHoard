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
