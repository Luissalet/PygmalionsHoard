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
