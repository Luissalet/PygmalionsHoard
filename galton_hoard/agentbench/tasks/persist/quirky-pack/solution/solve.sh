#!/bin/bash
cd /
mapfile -t F < <(find /app/src -type f | LC_ALL=C sort)
pack --out /app/dist/release.pk --level 9 --manifest -- "${F[@]}"
