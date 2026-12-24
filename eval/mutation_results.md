# Mutation suite results (synthetic errors, not model errors)

Base statements: 43 stored (true) + 10 generated keyed (true). Mutants: 753.
caught = status not `supported`; `unsupported` = the checker found the fault, `uncertain` = it declined to verify.

| mutation type | mutants | unsupported | uncertain | survived (supported) | caught % |
|---|---|---|---|---|---|
| extra named track (not cited) | 43 | 43 | 0 | 0 | 100.0 |
| swapped aggregate key | 90 | 34 | 56 | 0 | 100.0 |
| unknown aggregate key | 30 | 30 | 0 | 0 | 100.0 |
| unsupported wording appended | 159 | 159 | 0 | 0 | 100.0 |
| wrong class | 18 | 18 | 0 | 0 | 100.0 |
| wrong count (large) | 73 | 73 | 0 | 0 | 100.0 |
| wrong count (minus one) | 73 | 73 | 0 | 0 | 100.0 |
| wrong count (plus one) | 73 | 73 | 0 | 0 | 100.0 |
| wrong direction | 25 | 25 | 0 | 0 | 100.0 |
| wrong group (cites events outside the counted group) | 29 | 9 | 20 | 0 | 100.0 |
| wrong rule (invented name) | 9 | 9 | 0 | 0 | 100.0 |
| wrong rule (kind: crossed a line) | 8 | 8 | 0 | 0 | 100.0 |
| wrong rule (other camera's name) | 9 | 9 | 0 | 0 | 100.0 |
| wrong second (0.3 s off) | 27 | 27 | 0 | 0 | 100.0 |
| wrong second (another cited event's) | 13 | 8 | 5 | 0 | 100.0 |
| wrong second (shifted) | 40 | 37 | 3 | 0 | 100.0 |
| wrong track id (nonexistent) | 18 | 18 | 0 | 0 | 100.0 |
| wrong track id (not cited) | 16 | 16 | 0 | 0 | 100.0 |
| **all** | 753 | 669 | 84 | 0 | 100.0 |

Base statements the checker does not read as `supported` before mutation: 0

## Survivors (0)
