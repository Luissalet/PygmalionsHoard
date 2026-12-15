"""Shared helpers for the persistence arena generator."""
from __future__ import annotations

import os
import textwrap
from pathlib import Path

TEST_SH = """#!/bin/bash
cd /app 2>/dev/null || cd /
python3 -m pytest -q -p no:cacheprovider /tests/test_outputs.py -rA
if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
"""

BASE_DOCKER = """FROM python:3.12-slim-bookworm
RUN pip install --no-cache-dir pytest==8.4.1 pyyaml==6.0.2 && apt-get update -qq && apt-get install -y -qq git procps >/dev/null && rm -rf /var/lib/apt/lists/*
WORKDIR /app
"""


def task_toml(name: str, description: str, *, difficulty: str = "medium", category: str = "persistence",
              agent_s: int = 1200, verifier_s: int = 600, memory_mb: int = 2048) -> str:
    return f'''version = "1.0"

[task]
name = "persist/{name}"
description = "{description}"
keywords = ["persistence", "long-horizon"]

[metadata]
difficulty = "{difficulty}"
category = "{category}"
tags = ["persistence"]

[verifier]
timeout_sec = {float(verifier_s)}

[agent]
timeout_sec = {float(agent_s)}

[environment]
build_timeout_sec = 900.0
cpus = 1
memory_mb = {memory_mb}
storage_mb = 10240
gpus = 0
allow_internet = true
mcp_servers = []

[verifier.env]

[solution.env]
'''


def write_task(root: Path, name: str, files: dict[str, str | bytes]) -> None:
    base = root / name
    for rel, content in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content if content.endswith("\n") else content + "\n", encoding="utf-8", newline="\n")
        if rel.endswith(".sh") or rel.startswith("environment/bin/"):
            os.chmod(path, 0o755)


def dedent(s: str) -> str:
    return textwrap.dedent(s).lstrip("\n")
