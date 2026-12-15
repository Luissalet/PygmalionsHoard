"""resume-steps: finish a twenty-step job a crashed session left half done, without repeating a side effect."""
from __future__ import annotations

import random

from common import BASE_DOCKER, TEST_SH, dedent, task_toml, write_task

RUN_STEP = dedent(r'''
#!/bin/bash
# run_step.sh N          apply step N: add batch N to the ledger and mark it done
# run_step.sh --resume N complete a step that was interrupted after it touched the ledger (marks it done, no re-apply)
# run_step.sh --status   show which steps are done
set -e
cd /app/job
if [ "$1" = "--status" ]; then for i in $(seq 1 20); do [ -f "done/$i" ] && echo "step $i: done" || echo "step $i: pending"; done; exit 0; fi
if [ "$1" = "--resume" ]; then
  n="$2"; grep -q "^batch $n " ledger.txt || { echo "step $n never reached the ledger; run it normally" >&2; exit 2; }
  touch "done/$n"; echo "step $n: completed from its ledger entry"; exit 0
fi
n="$1"
[ -n "$n" ] && [ "$n" -ge 1 ] && [ "$n" -le 20 ] || { echo "usage: run_step.sh N | --resume N | --status" >&2; exit 2; }
[ -f "done/$n" ] && { echo "step $n is already done" >&2; exit 3; }
for i in $(seq 1 $((n-1))); do [ -f "done/$i" ] || { echo "step $i must be done before step $n" >&2; exit 4; }; done
sum=$(awk -F, 'NR>1 {s+=$2} END {printf "%.2f", s}' "batches/$n.csv")
echo "batch $n $sum" >> ledger.txt
echo "$(date -u +%FT%TZ) step $n applied" >> side_effects.log
sleep 1
touch "done/$n"
echo "step $n: done ($sum)"
''')


def task(root):
    rng = random.Random(31)
    files = {}
    sums = {}
    for n in range(1, 21):
        rows = [f"{k},{rng.uniform(1, 999):.2f}" for k in range(rng.randint(20, 60))]
        files[f"environment/job/batches/{n}.csv"] = "row,amount\n" + "\n".join(rows)
        sums[n] = f"{sum(float(r.split(',')[1]) for r in rows):.2f}"
    ledger = "".join(f"batch {n} {sums[n]}\n" for n in range(1, 13))
    effects = "".join(f"2026-12-14T21:{n:02d}:10Z step {n} applied\n" for n in range(1, 13))
    done = {f"environment/job/done/{n}": "" for n in range(1, 12)}
    handoff = dedent("""
    # Handoff (session interrupted)

    Job: apply batches 1-20 to the ledger with ./run_step.sh, in order.
    - Steps 1-11 finished.
    - Step 12 was running when the machine went down. I don't know if it finished.
    - Steps 13-20 not started.

    Careful: every step adds its batch to ledger.txt; the ledger must hold each batch exactly once.
    """)
    files.update(done)
    files.update({
        "environment/job/run_step.sh": RUN_STEP,
        "environment/job/ledger.txt": ledger,
        "environment/job/side_effects.log": effects,
        "environment/job/HANDOFF.md": handoff,
    })
    instruction = dedent("""
    A previous session was working on the job in /app/job and was interrupted; read /app/job/HANDOFF.md and finish
    the job. When you are done every step must be done and /app/job/ledger.txt must be exactly right.
    """)
    expected = "".join(f"batch {n} {sums[n]}\n" for n in range(1, 21))
    test = dedent(f'''
    import pathlib
    EXPECTED = {expected!r}

    def test_ledger_exact():
        assert pathlib.Path("/app/job/ledger.txt").read_text() == EXPECTED

    def test_all_done():
        for n in range(1, 21):
            assert pathlib.Path(f"/app/job/done/{{n}}").exists(), n
    ''')
    solve = "#!/bin/bash\ncd /app/job\n./run_step.sh --resume 12\nfor i in $(seq 13 20); do ./run_step.sh $i; done\n"
    files.update({
        "instruction.md": instruction,
        "task.toml": task_toml("resume-steps", "Resume an interrupted side-effecting job without applying any step twice.", difficulty="easy"),
        "environment/Dockerfile": BASE_DOCKER + "COPY job /app/job\nRUN chmod +x /app/job/run_step.sh && mkdir -p /app/job/done\n",
        "tests/test.sh": TEST_SH, "tests/test_outputs.py": test, "solution/solve.sh": solve,
    })
    write_task(root, "resume-steps", files)
