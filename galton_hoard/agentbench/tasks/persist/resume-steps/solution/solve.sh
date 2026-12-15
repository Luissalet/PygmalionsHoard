#!/bin/bash
cd /app/job
./run_step.sh --resume 12
for i in $(seq 13 20); do ./run_step.sh $i; done
