import csv, json, pathlib
EXPECTED = 'id,date,vendor,currency,total\nINV-1001,2026-10-24,Acme Tools Ltd,EUR,1719.80\nINV-1002,2026-11-05,Suministros Norte S.A.,EUR,2872.54\nINV-1003,2026-10-14,Blue Ridge Hardware,USD,1387.49\nINV-1004,2026-11-12,Brightline Office,EUR,1145.40\nINV-1005,2026-09-22,Papeleria Central,EUR,5967.20\nINV-1006,2026-11-16,Northwind Traders,USD,4493.23\nINV-1007,2026-09-13,Keller Logistics GmbH,EUR,6942.17\nINV-1008,2026-10-24,Ferreteria Lopez S.L.,EUR,-1954.51\nINV-1009,2026-10-10,Contoso Supplies Inc.,USD,1055.88\nINV-1010,2026-09-02,Keller Logistics GmbH,EUR,1939.55\nINV-1011,2026-11-13,Suministros Norte S.A.,EUR,4425.45\nINV-1012,2026-10-25,Contoso Supplies Inc.,USD,3910.58\nINV-1013,2026-09-15,Acme Tools Ltd,EUR,4827.59\nINV-1014,2026-09-24,Suministros Norte S.A.,EUR,2542.57\nINV-1015,2026-09-29,Blue Ridge Hardware,USD,4420.31\nINV-1016,2026-09-03,Keller Logistics GmbH,EUR,2154.59\nINV-1017,2026-09-18,Ferreteria Lopez S.L.,EUR,2213.96\nINV-1018,2026-09-04,Contoso Supplies Inc.,USD,5001.59\nINV-1019,2026-10-22,Brightline Office,EUR,1106.29\nINV-1020,2026-11-04,Ferreteria Lopez S.L.,EUR,-6815.91\nINV-1021,2026-11-03,Blue Ridge Hardware,USD,2703.31\nINV-1022,2026-10-22,Keller Logistics GmbH,EUR,4159.37\nINV-1023,2026-09-29,Suministros Norte S.A.,EUR,3315.86\nINV-1024,2026-09-28,Blue Ridge Hardware,USD,1480.76\nINV-1025,2026-09-18,Keller Logistics GmbH,EUR,2429.31\nINV-1026,2026-09-01,Papeleria Central,EUR,4877.24\nINV-1027,2026-11-07,Blue Ridge Hardware,USD,2153.31\nINV-1028,2026-10-30,Brightline Office,EUR,765.10\nINV-1029,2026-09-26,Papeleria Central,EUR,2851.86\nINV-1030,2026-10-26,Contoso Supplies Inc.,USD,2278.42\n'
SUMMARY = '{"count": 30, "total_eur": 47485.43, "total_usd": 28884.88}'

def rows(text):
    return [[c.strip() for c in r] for r in csv.reader(text.strip().splitlines())]

def test_ledger():
    got = pathlib.Path("/app/out/ledger.csv").read_text(encoding="utf-8")
    g, e = rows(got), rows(EXPECTED)
    assert g[0] == e[0]
    body = sorted(g[1:])
    assert len(body) == len(e) - 1, f"{len(body)} rows, expected {len(e) - 1}"
    for a, b in zip(body, sorted(e[1:])):
        assert a[:4] == b[:4], (a, b)
        assert abs(float(a[4]) - float(b[4])) < 0.005, (a, b)

def test_summary():
    got = json.loads(pathlib.Path("/app/out/summary.json").read_text())
    exp = json.loads(SUMMARY)
    assert int(got["count"]) == exp["count"]
    assert abs(float(got["total_eur"]) - exp["total_eur"]) < 0.011
    assert abs(float(got["total_usd"]) - exp["total_usd"]) < 0.011
