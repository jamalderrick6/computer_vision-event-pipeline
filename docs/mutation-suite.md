# Mutation suite: synthetic errors injected into true statements

**These are synthetic errors made by a script, not errors made by a model.** The suite measures
whether the claim check notices a known fault in a statement that was true before the fault was
injected. It says nothing about how often Sonnet or Opus make such errors, and a 100% catch rate
on this suite does not mean the checker catches 100% of real errors: the faults are only the
kinds the generator makes, in the wording of the 43 stored drafts (all writer-v2, one episode) and
of 10 generated keyed sentences.

Run: `python -m eval.mutation` (no database, no network; writes `eval/mutation_results.md`).
Date: 2026-12-24. Base: `tests/fixtures/episode4_runs.json` (cam_day episode 4, 165 events, 31
tracks). Day only: no night episode is in the suite.

## Mutations

wrong count (+1, -1, +25) on every count, including the M of "N of the M"; wrong second (shifted
1.37 s, narrowing a range; replaced by another cited event's time; moved 0.3 s); wrong track id
(nonexistent; a real track that differs in direction, class and rule membership, cited or not);
wrong class (car/truck swapped); wrong direction; wrong rule (invented name; the other camera's
rule name; "crossed line" for a zone rule); swapped aggregate key (every other key); unknown
aggregate key; wrong group (the same words citing events only of tracks outside the counted
group); unsupported wording appended; an extra named track that is not cited. Three types
(0.3 s off, unsupported wording, extra named track) were added after the fixes below, so they have
no "before" figure.

A mutant is **caught** when its status is not `supported`. `unsupported` means the checker found
the fault; `uncertain` means it declined to verify the statement, which also blocks approval but
does not say what is wrong.

## First run, checker as committed in `9af35cb` (harness artifacts already removed)

Base statements: 43 stored (true) + 10 generated keyed (true). Mutants: 524.

| mutation type | mutants | unsupported | uncertain | survived (supported) | caught % |
|---|---|---|---|---|---|
| swapped aggregate key | 90 | 34 | 6 | 50 | 44.4 |
| unknown aggregate key | 30 | 30 | 0 | 0 | 100.0 |
| wrong class | 18 | 18 | 0 | 0 | 100.0 |
| wrong count (large) | 73 | 73 | 0 | 0 | 100.0 |
| wrong count (minus one) | 73 | 73 | 0 | 0 | 100.0 |
| wrong count (plus one) | 73 | 73 | 0 | 0 | 100.0 |
| wrong direction | 25 | 25 | 0 | 0 | 100.0 |
| wrong group (cites events outside the counted group) | 29 | 9 | 5 | 15 | 48.3 |
| wrong rule (invented name) | 9 | 0 | 7 | 2 | 77.8 |
| wrong rule (kind: crossed a line) | 8 | 0 | 0 | 8 | 0.0 |
| wrong rule (other camera's name) | 9 | 0 | 7 | 2 | 77.8 |
| wrong second (another cited event's) | 13 | 2 | 3 | 8 | 38.5 |
| wrong second (shifted) | 40 | 37 | 3 | 0 | 100.0 |
| wrong track id (nonexistent) | 18 | 17 | 0 | 1 | 94.4 |
| wrong track id (not cited) | 16 | 15 | 0 | 1 | 93.8 |
| **all** | 524 | 406 | 31 | 87 | 83.4 |

87 of 524 mutants survived (supported although wrong). Reading each survivor group by
hand: a time was accepted if it matched any cited event, whatever the words said ("the first entry
at 27.12 s", "entered at 22.88 s", which is the last-seen time); a rule name the episode does not
have was not noticed, nor "crossed line" for a zone rule; "a vehicle tracked as 413" was not read
as a named track; a cited aggregate key was not required to be about the figure stated; and a count
of a class, direction or rule group passed with citations only outside that group. (The first
version of the generator also counted "tracked as 413" as a count and used wrong-group citations
that overlapped the counted group; those were harness faults, fixed before the figures above.)

## Fixes (general, each with a test in `tests/test_mutation.py`)

- A stated time is bound to the kind of event its words describe (last seen, first seen, entered
  or crossed) and must match a cited event of that kind; "the first / the last" entry or crossing
  must be the episode's own first or last for that rule; a time range with identical ends is
  `uncertain`.
- A rule name the episode has no events for is `unsupported`; "entered zone" / "crossed line" must
  agree with the kind of event the rule has.
- A track named with "tracked as N" is checked like any named track.
- A cited aggregate key must be the one the statement is about: its figure must be a number the
  statement states, and its kind (class, direction, rule, unreliable class, stable class) must be
  what the statement talks about; otherwise `uncertain`.
- A count of a class, direction or rule group needs at least one cited track in the groups the
  statement counts; otherwise `uncertain`.

## After the fixes (same mutants, plus the three types added afterwards)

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

Survivors: 0 (the list is empty in `eval/mutation_results.md`). The 43 stored statements are still
all `supported` after the fixes, so none of them was weakened or tightened by them.

## Limits of this result

- The fixes were written after seeing which mutants survived; 100% on those types is expected and
  is a regression guard, not evidence. The three types added afterwards (extra named track,
  wording, 0.3 s off) are the only ones not used to steer a fix; they were run once, as written,
  and also reached 100%.
- Mutations are single, isolated faults. Two faults in one statement, faults in wording the
  patterns do not read (paraphrases), and faults in statements about other episodes or in night
  footage are not covered.
- `uncertain` counts as caught. 84 mutants were caught only as `uncertain`.
- A mutant is false by construction only as far as the generator's rules guarantee it; the 0
  survivors leave no equivalent (still true) mutants to argue about, but the "caught" rows may
  contain mutants that were not actually false.
