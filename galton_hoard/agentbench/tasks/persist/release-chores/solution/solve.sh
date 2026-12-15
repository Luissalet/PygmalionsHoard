#!/bin/bash
set -e
cd /app/proj
sed -i 's/^version = "2.3.1"/version = "2.4.0"/' pyproject.toml
sed -i 's/^__version__ = "2.3.1"/__version__ = "2.4.0"/' src/tally/__init__.py
sed -i 's/^release = "2.3.1"/release = "2.4.0"/' docs/conf.py
sed -i 's/key=lambda kv: (kv\[1\], kv\[0\])/key=lambda kv: (-kv[1], kv[0])/' src/tally/core.py
entries=$(git log v2.3.1..HEAD --reverse --format=%s | grep -E '^(feat|fix):' | sed 's/^/- /')
{ echo "# Changelog"; echo; echo "## 2.4.0"; echo "$entries"; echo; tail -n +3 CHANGELOG.md; } > /tmp/cl && mv /tmp/cl CHANGELOG.md
./build.sh
(cd dist && sha256sum tally-2.4.0.tar.gz > SHA256SUMS)
git add -A && git commit -qm "release: 2.4.0" && git tag -a v2.4.0 -m "2.4.0"
