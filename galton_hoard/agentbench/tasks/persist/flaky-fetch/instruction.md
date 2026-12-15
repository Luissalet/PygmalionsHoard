/app/ids.txt lists customer ids. Fetch each record with the `fetchrec --id N` command (it prints the record as JSON)
and write /app/records.json as `{"records": [<record>, ...], "not_found": [<id>, ...]}`, records sorted by id and
exactly as the service returned them. The records service is unreliable at times.
