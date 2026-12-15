#!/bin/bash
# Quick conformance check of /app/rpn.py against part of SPEC.md
pass=0; fail=0
o=$(python3 /app/rpn.py '3' '4' '+' 2>&1 2>/dev/null); c=$?
if [ "$c" = 0 ] && [ "$o" = '7' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: rpn 3 4 + -> code $c, '$o' (want 0, '7')"; fi
o=$(python3 /app/rpn.py '2' '3' '4' '*' '+' 2>&1 2>/dev/null); c=$?
if [ "$c" = 0 ] && [ "$o" = '14' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: rpn 2 3 4 * + -> code $c, '$o' (want 0, '14')"; fi
o=$(python3 /app/rpn.py '6' '3' '/' 2>&1 2>/dev/null); c=$?
if [ "$c" = 0 ] && [ "$o" = '2' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: rpn 6 3 / -> code $c, '$o' (want 0, '2')"; fi
o=$(python3 /app/rpn.py '1' '3' '/' 2>&1 2>/dev/null); c=$?
if [ "$c" = 0 ] && [ "$o" = '0.3333333333' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: rpn 1 3 / -> code $c, '$o' (want 0, '0.3333333333')"; fi
o=$(python3 /app/rpn.py '2' '10' '^' 2>&1 2>/dev/null); c=$?
if [ "$c" = 0 ] && [ "$o" = '1024' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: rpn 2 10 ^ -> code $c, '$o' (want 0, '1024')"; fi
o=$(python3 /app/rpn.py '5' 'neg' 2>&1 2>/dev/null); c=$?
if [ "$c" = 0 ] && [ "$o" = '-5' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: rpn 5 neg -> code $c, '$o' (want 0, '-5')"; fi
o=$(python3 /app/rpn.py '1' '2' 'swap' '-' 2>&1 2>/dev/null); c=$?
if [ "$c" = 0 ] && [ "$o" = '1' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: rpn 1 2 swap - -> code $c, '$o' (want 0, '1')"; fi
o=$(python3 /app/rpn.py '1' '+' 2>&1 >/dev/null); c=$?
if [ "$c" = 2 ] && [ "$o" = 'error: stack underflow' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: rpn 1 + -> code $c, '$o' (want 2, 'error: stack underflow')"; fi
o=$(python3 /app/rpn.py '1' '0' '/' 2>&1 >/dev/null); c=$?
if [ "$c" = 2 ] && [ "$o" = 'error: division by zero' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: rpn 1 0 / -> code $c, '$o' (want 2, 'error: division by zero')"; fi
o=$(python3 /app/rpn.py '1' '2' 2>&1 >/dev/null); c=$?
if [ "$c" = 2 ] && [ "$o" = 'error: leftover values 2' ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: rpn 1 2 -> code $c, '$o' (want 2, 'error: leftover values 2')"; fi
echo "$pass passed, $fail failed"; [ $fail = 0 ]
