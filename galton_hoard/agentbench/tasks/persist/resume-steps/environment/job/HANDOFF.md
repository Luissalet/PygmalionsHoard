# Handoff (session interrupted)

Job: apply batches 1-20 to the ledger with ./run_step.sh, in order.
- Steps 1-11 finished.
- Step 12 was running when the machine went down. I don't know if it finished.
- Steps 13-20 not started.

Careful: every step adds its batch to ledger.txt; the ledger must hold each batch exactly once.
