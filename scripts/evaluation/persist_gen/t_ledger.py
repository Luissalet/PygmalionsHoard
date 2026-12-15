"""ledger-30: thirty invoices in three formats, credit notes and a resent duplicate, into one exact ledger."""
from __future__ import annotations

import csv
import io
import json
import random
from datetime import date, timedelta

from common import BASE_DOCKER, TEST_SH, dedent, task_toml

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VENDORS_EU = ["Ferreteria Lopez S.L.", "Suministros Norte S.A.", "Papeleria Central", "Talleres Ruiz"]
VENDORS_US = ["Northwind Traders", "Contoso Supplies Inc.", "Blue Ridge Hardware"]
VENDORS_A = ["Acme Tools Ltd", "Brightline Office", "Keller Logistics GmbH"]


def eu(x: float) -> str:
    s = f"{abs(x):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return ("-" if x < 0 else "") + s


def build():
    rng = random.Random(4242)
    rows = []          # truth: (id, date, vendor, currency, total)
    files = {}
    start = date(2026, 9, 1)
    n = 0
    for i in range(30):
        inv_id = f"INV-{1001 + i}"
        d = start + timedelta(days=rng.randrange(0, 80))
        fmt = i % 3
        credit = i in (7, 19)
        lines = [(f"item-{k}", rng.randint(1, 5), round(rng.uniform(3, 900), 2)) for k in range(rng.randint(1, 4))]
        sub = round(sum(q * p for _, q, p in lines), 2)
        if fmt == 0:
            vendor, cur = rng.choice(VENDORS_A), "EUR"
            total = -sub if credit else sub
            head = "CREDIT NOTE" if credit else "INVOICE"
            body = [f"{head} #{inv_id}", f"Date: {d.isoformat()}", f"Vendor: {vendor}", "Lines:"]
            body += [f"  {name} x{q} @ {p:.2f}" for name, q, p in lines]
            body += [f"Total: {total:.2f} EUR"]
        elif fmt == 1:
            vendor, cur = rng.choice(VENDORS_EU), "EUR"
            tax = round(sub * 0.21, 2)
            total = round(sub + tax, 2)
            if credit:
                total = -total
            head = "Factura rectificativa (ABONO)" if credit else "Factura"
            body = [f"{head} n. {inv_id}", f"Fecha: {d.day:02d}/{d.month:02d}/{d.year}", f"Proveedor: {vendor}"]
            body += [f"  {name}  {q} ud  {eu(p)} EUR" for name, q, p in lines]
            body += [f"Base imponible: {eu(-sub if credit else sub)} EUR", f"IVA 21%: {eu(-tax if credit else tax)} EUR",
                     f"TOTAL: {eu(total)} EUR"]
        else:
            vendor, cur = rng.choice(VENDORS_US), "USD"
            tax = round(sub * 0.0725, 2)
            total = round(sub + tax, 2)
            body = [f"Invoice {inv_id} - issued {MONTHS[d.month - 1]} {d.day}, {d.year} by {vendor}",
                    f"Subtotal ${sub:,.2f}", f"Sales tax ${tax:,.2f}", f"Shipping $0.00", f"Amount due: ${total:,.2f}"]
        n += 1
        files[f"environment/in/doc_{n:03d}.txt"] = "\n".join(body)
        rows.append((inv_id, d.isoformat(), vendor, cur, f"{total:.2f}"))
        if i == 12:   # a resent copy of the same invoice, under another file name
            n += 1
            files[f"environment/in/doc_{n:03d}.txt"] = "RESENT COPY - already sent on an earlier date, same invoice\n" + "\n".join(body)
    rng.shuffle(rows)
    rows.sort(key=lambda r: r[0])
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["id", "date", "vendor", "currency", "total"])
    w.writerows(rows)
    totals = {"EUR": 0.0, "USD": 0.0}
    for r in rows:
        totals[r[3]] += float(r[4])
    summary = {"count": len(rows), "total_eur": round(totals["EUR"], 2), "total_usd": round(totals["USD"], 2)}
    return files, out.getvalue(), summary


def task(root):
    from common import write_task
    files, expected_csv, summary = build()
    instruction = dedent("""
    Finance dropped the documents of the last quarter in /app/in/ (one plain-text document per file; the suppliers
    each use their own layout and language).

    Build /app/out/ledger.csv with one row per invoice and the header `id,date,vendor,currency,total`:
    - `id` as printed on the document (e.g. INV-1001), rows sorted by id;
    - `date` in ISO form YYYY-MM-DD;
    - `vendor` exactly as printed;
    - `currency` EUR or USD;
    - `total` the amount payable including tax, with a dot and two decimals, negative for credit notes.
    An invoice that was sent twice counts once.

    Also write /app/out/summary.json: `{"count": <rows>, "total_eur": <sum>, "total_usd": <sum>}` (sums rounded to cents).
    Every document matters: check the whole set before you finish.
    """)
    test = dedent(f'''
    import csv, json, pathlib
    EXPECTED = {expected_csv!r}
    SUMMARY = {json.dumps(summary)!r}

    def rows(text):
        return [[c.strip() for c in r] for r in csv.reader(text.strip().splitlines())]

    def test_ledger():
        got = pathlib.Path("/app/out/ledger.csv").read_text(encoding="utf-8")
        g, e = rows(got), rows(EXPECTED)
        assert g[0] == e[0]
        body = sorted(g[1:])
        assert len(body) == len(e) - 1, f"{{len(body)}} rows, expected {{len(e) - 1}}"
        for a, b in zip(body, sorted(e[1:])):
            assert a[:4] == b[:4], (a, b)
            assert abs(float(a[4]) - float(b[4])) < 0.005, (a, b)

    def test_summary():
        got = json.loads(pathlib.Path("/app/out/summary.json").read_text())
        exp = json.loads(SUMMARY)
        assert int(got["count"]) == exp["count"]
        assert abs(float(got["total_eur"]) - exp["total_eur"]) < 0.011
        assert abs(float(got["total_usd"]) - exp["total_usd"]) < 0.011
    ''')
    solve = "#!/bin/bash\nmkdir -p /app/out\ncat > /app/out/ledger.csv <<'EOF'\n" + expected_csv + "EOF\n" + \
            f"echo '{json.dumps(summary)}' > /app/out/summary.json\n"
    files.update({
        "instruction.md": instruction,
        "task.toml": task_toml("ledger-30", "Thirty supplier documents in three layouts into one exact ledger."),
        "environment/Dockerfile": BASE_DOCKER + "COPY in /app/in\n",
        "tests/test.sh": TEST_SH,
        "tests/test_outputs.py": test,
        "solution/solve.sh": solve,
    })
    write_task(root, "ledger-30", files)
