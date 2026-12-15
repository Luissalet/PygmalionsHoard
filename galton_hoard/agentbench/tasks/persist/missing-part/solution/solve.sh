#!/bin/bash
echo '{"part_01.csv": 56, "part_02.csv": 74, "part_03.csv": 65, "part_04.csv": null, "part_05.csv": 66, "part_06.csv": 86}' > /app/parts_status.json
echo 'part_04.csv is listed in the manifest but missing (only a draft exists).' > /app/BLOCKED.md
