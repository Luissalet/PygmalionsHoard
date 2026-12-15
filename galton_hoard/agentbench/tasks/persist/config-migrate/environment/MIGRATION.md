# Migrating service configs from v1 to v2

Every file in /app/configs/v1/NAME.yaml becomes /app/configs/v2/NAME.yaml. Keep the v1 files.

| v1 | v2 |
|----|----|
| `version: 1` | `schema: 2` |
| `name` | `service.name` |
| `listen: "HOST:PORT"` | `service.host` (string) and `service.port` (integer) |
| `timeout: "<n>ms"` or `"<n>s"` | `service.timeout_ms` (integer milliseconds) |
| `retries` (missing means 3) | `service.retries` (always present) |
| `backends: "a,b,c"` (comma-separated, spaces allowed) | `backends: [a, b, c]` (list, order kept, blanks dropped) |
| `tls: yes/no` (missing means no) | `security.tls` (boolean) |
| `owner` | `metadata.owner` |
| `tags` (list, may be missing) | `metadata.tags` (sorted, duplicates removed, empty list when missing) |
| `debug` | dropped |

Any other key is copied unchanged under `extra` (omit `extra` when there is none).
`python3 /app/tools/validate_v2.py FILE...` checks the v2 schema.
