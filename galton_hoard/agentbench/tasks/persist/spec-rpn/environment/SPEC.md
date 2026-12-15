# rpn - reverse Polish calculator

`python3 /app/rpn.py TOKEN...` evaluates the tokens left to right on a stack and prints the result.

## Tokens
- A number: an integer or decimal, optionally negative (`3`, `-2`, `0.5`, `-1.25`). Pushed.
- `+ - * /`: pop b, pop a, push a OP b. `/` is true division.
- `^`: pop b, pop a, push a to the power b.
- `%`: pop b, pop a, push a modulo b; the result has the sign of b (as in floored division).
- `neg`: negate the top value.
- `dup`: push a copy of the top value. `swap`: exchange the two top values. `drop`: discard the top value.
- `sum`: pop every value on the stack and push their total (an empty stack gives 0).
- `>NAME`: pop the top value into variable NAME (letters only). `NAME`: push the value of variable NAME.

## Output
On success print the single value left on the stack and exit 0. Integers print without a decimal point (`7`,
`-3`); any value equal to an integer prints as that integer (`6/3` prints `2`). Other values print with up to 10
significant digits, without trailing zeros (`0.3333333333`, `2.5`).

## Errors
Print one line to standard error and exit with status 2, printing nothing on standard output:
- `error: stack underflow` when an operator needs more values than the stack holds;
- `error: division by zero` for `/` or `%` by zero;
- `error: unknown token TOKEN` for anything else (including an unset variable), naming the token;
- `error: leftover values N` when the evaluation ends with N values on the stack and N is not 1 (N may be 0).
