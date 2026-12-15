/app/logs holds a day of access logs from the API gateway (several files, some gzip-compressed; one request per
line). Answer three questions in /app/answer.json:

{
  "error_users_10_12": <number of distinct users with at least one ERROR line whose timestamp is at or after
                        2026-11-03T10:00:00Z and before 2026-11-03T12:00:00Z>,
  "top3_p95": [[<endpoint>, <p95 latency in ms>], ...]   (the 3 endpoints with the highest p95 latency over
               requests with status 200, highest first, ties by endpoint name; an endpoint is the path with every
               all-digit segment replaced by {id}, e.g. /api/orders/{id}; p95 is the nearest-rank percentile:
               the value at 1-based rank ceil(0.95 * n) of the sorted latencies),
  "slowest_rid": <rid of the request with the highest latency_ms over all lines, ties by the smallest rid>
}
