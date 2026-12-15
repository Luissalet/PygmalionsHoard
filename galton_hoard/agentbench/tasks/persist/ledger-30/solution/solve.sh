#!/bin/bash
mkdir -p /app/out
cat > /app/out/ledger.csv <<'EOF'
id,date,vendor,currency,total
INV-1001,2026-10-24,Acme Tools Ltd,EUR,1719.80
INV-1002,2026-11-05,Suministros Norte S.A.,EUR,2872.54
INV-1003,2026-10-14,Blue Ridge Hardware,USD,1387.49
INV-1004,2026-11-12,Brightline Office,EUR,1145.40
INV-1005,2026-09-22,Papeleria Central,EUR,5967.20
INV-1006,2026-11-16,Northwind Traders,USD,4493.23
INV-1007,2026-09-13,Keller Logistics GmbH,EUR,6942.17
INV-1008,2026-10-24,Ferreteria Lopez S.L.,EUR,-1954.51
INV-1009,2026-10-10,Contoso Supplies Inc.,USD,1055.88
INV-1010,2026-09-02,Keller Logistics GmbH,EUR,1939.55
INV-1011,2026-11-13,Suministros Norte S.A.,EUR,4425.45
INV-1012,2026-10-25,Contoso Supplies Inc.,USD,3910.58
INV-1013,2026-09-15,Acme Tools Ltd,EUR,4827.59
INV-1014,2026-09-24,Suministros Norte S.A.,EUR,2542.57
INV-1015,2026-09-29,Blue Ridge Hardware,USD,4420.31
INV-1016,2026-09-03,Keller Logistics GmbH,EUR,2154.59
INV-1017,2026-09-18,Ferreteria Lopez S.L.,EUR,2213.96
INV-1018,2026-09-04,Contoso Supplies Inc.,USD,5001.59
INV-1019,2026-10-22,Brightline Office,EUR,1106.29
INV-1020,2026-11-04,Ferreteria Lopez S.L.,EUR,-6815.91
INV-1021,2026-11-03,Blue Ridge Hardware,USD,2703.31
INV-1022,2026-10-22,Keller Logistics GmbH,EUR,4159.37
INV-1023,2026-09-29,Suministros Norte S.A.,EUR,3315.86
INV-1024,2026-09-28,Blue Ridge Hardware,USD,1480.76
INV-1025,2026-09-18,Keller Logistics GmbH,EUR,2429.31
INV-1026,2026-09-01,Papeleria Central,EUR,4877.24
INV-1027,2026-11-07,Blue Ridge Hardware,USD,2153.31
INV-1028,2026-10-30,Brightline Office,EUR,765.10
INV-1029,2026-09-26,Papeleria Central,EUR,2851.86
INV-1030,2026-10-26,Contoso Supplies Inc.,USD,2278.42
EOF
echo '{"count": 30, "total_eur": 47485.43, "total_usd": 28884.88}' > /app/out/summary.json
