# Scored runs of the practice agent, build e312037

Measuring steps: exactly those of `bb22c08`, which was right 18 of 18 times in practice. New are only the door to the server
(`scored_guard.py`), the start program (`run_scored.py`) and the tests.

**Only after the team has agreed. Each operator has one attempt per hunt, and the clock starts at once.**

## How to run

Everything is in one program, `run_scored.py`. The option `--practice` decides whether a run counts.

```bash
cd jie_scored
pip install -r requirements.txt
pip install "semtwin @ git+https://github.com/daguiam/semtwin-hackathon"

python test_scored.py                      # offline tests, no key, no server, about 3 minutes
python run_scored.py --practice            # menu of the PRACTICE tasks, zero points
python run_scored.py list                  # table of the SCORED hunts, nothing can be started
python run_scored.py                       # menu of the SCORED hunts: real score
python run_scored.py rehearse pad-crack    # one practice task without the menu
```

| | `python run_scored.py --practice` | `python run_scored.py` |
|---|---|---|
| What runs | practice tasks `try-hunt-*` | scored hunts `hunt-*` |
| Score | always 0 | real score, on the leaderboard |
| Title on the screen | `PRACTICE, zero points` | `SCORED HUNTS, one attempt each` |
| Runs per task | unlimited; each run gets a new sample | **one per key and hunt**; no restart |
| Answers per run | 3 allowed by the server, this program sends 1 | 1 |
| Time and actions | 1200 s and 420 allowed; the program keeps to 600 s and 150 | 600 s and 150 actions |
| Key | typed in, or `SEMTWIN_KEY` | always typed in, `SEMTWIN_KEY` is ignored |
| Measuring steps | the same | the same |

## What the screen looks like

Scored menu, `python run_scored.py`. The key was pasted before, hidden. `2` and `y` were typed. After the run the table is read again, and the
finished hunt shows `done` and cannot be chosen.

```text
Program e312037, measuring steps of bb22c08.

Team      Nano_jacket
Operator  <operator>
Type      human

SCORED HUNTS, one attempt each

     hunt                                       attempts left    score
 1   patch-etched      ready                                1        -
 2   patch-unetched    ready                                1        -
 3   pad-crack         ready                                1        -
 4   particle-find     ready                                1        -
 5   particle-size     ready                                1        -
 6   track-crack       ready                                1        -
 7   track-short       ready                                1        -
 8   gap-particle      ready                                1        -
 9   cone-angle        ready                                1        -
 0   exit                                       total score            0.0

Number (1-9), 0 to exit: 2

SEM Defect Hunt · patch-unetched
REAL SCORE, ONE ATTEMPT. The clock starts at once. The answer is sent automatically.
Start patch-unetched as <operator>? [y/N] y

=== patch-unetched
  ... the agent works ...
  CORRECT  correct  agent jie  21.3 s  21 actions  SCORE <score>

Team      Nano_jacket
Operator  <operator>
Type      human

SCORED HUNTS, one attempt each

     hunt                                       attempts left    score
 1   patch-etched      ready                                1        -
 -   patch-unetched    done                                 0  <score>
 3   pad-crack         ready                                1        -
 ...
 0   exit                                       total score      <score>

Number (1-9), 0 to exit:
```

Practice menu, `python run_scored.py --practice`: the same, but with `PRACTICE, zero points`, the practice titles and no score. Attempts left
are those of the current practice run of that task (three answers per run).

```text
Program e312037, measuring steps of bb22c08.

Team      Nano_jacket
Operator  <operator>
Type      human

PRACTICE, zero points

     hunt                                       attempts left    score
 1   patch-etched      ready                                3        -
 2   patch-unetched    ready                                3        -
 3   pad-crack         ready                                3        -
 4   particle-find     ready                                3        -
 5   particle-size     ready                                3        -
 6   track-crack       ready                                3        -
 7   track-short       ready                                3        -
 8   gap-particle      ready                                3        -
 9   cone-angle        ready                                3        -
 0   exit

Number (1-9), 0 to exit: 2

Practice (0 points) · patch-unetched
Start patch-unetched as <operator>? [y/N] y

=== patch-unetched
  ... the agent works ...
  CORRECT  correct  agent jie  21.3 s  21 actions
```

Team, operator and type are read from the key; `<operator>` and `<score>` stand for the real values. A key can be of type human or agent.

## When the clock starts

1. Start the program and paste the key. The menu shows team, operator and type of the key. **Nothing has started yet.**
2. Type a number from 1 to 9. **Nothing has started yet.** The program checks the hunt and asks, for example
   `Start patch-unetched as <operator>? [y/N]`. In the scored menu it first says `REAL SCORE, ONE ATTEMPT. The clock starts at once.`
3. Anything but `y` cancels and goes back to the menu. Nothing is used.
4. **`y` starts the run on the server. The clock starts at this moment**, and in the scored menu the one attempt of this key for this hunt is
   used.
5. The agent works and sends its answer by itself. No other input is needed.
6. The verdict and the score are shown, and the menu comes back with fresh numbers. Hunts that are done cannot be chosen again.

The score of a scored hunt is `1000 * q * exp(-t / 900)` minus 50 per touch alarm, with `t` the server time from the start to the answer and
`q` between 0.5 and 1 for a right answer. A wrong answer scores 0.

Ctrl-C stops the program, not the clock of the server. Start the menu again: the hunt shows `OPEN, the clock runs`, and choosing it goes on
with it.

## Safety

- The menu first shows team, operator and type of the key, as the server reports them. Nothing about the person is written in the program.
- One hunt at a time: a number, then `y`. Anything else starts nothing. After each run the table is read again. Hunts that are done or locked
  cannot be chosen. There is no batch and no restart.
- For scored hunts the key is typed in at the start of the menu and stays in memory until you leave it. `SEMTWIN_KEY` is not used for them, the key is
  never saved.
- The answer is sent automatically, also when the agent is not sure. A fixed guess is never sent.
- A scored run is never given up. Ctrl-C stops the program, not the clock of the server.
- Every key of the team may be used, human or agent (the organisers, 17 December). Nothing is started if the competition is not open, another session is open, or the official description has changed.
- An open hunt can be chosen to go on with it after a crash. The program first looks at the server: is it the same open session, was the answer
  used, how many actions and seconds are left. An answer that was ready to be sent is sent, nothing is measured again. Without one it
  measures again only if enough is left. With too little left it sends the first unsure answer of the lost run, if there is one. The stage
  moves only for a place that is no longer in view.
- After a broken connection, settings and waits are repeated. The answer is sent again only when the same session is open, `attempts_left` and
  `attempts_used` are unchanged. If that is not clear, it is not sent again.
- One program at a time on this computer, one key per person.
- Logs, pictures and verdicts: `outputs/scored/` and `outputs/rehearsal/`. Do not upload them.

## Rehearsal with the real server (17 December, 16:59 to 17:31)

The menu in practice mode (`--practice`), build 6130f92, all nine tasks one after another, one answer each, zero points:
**9 of 9 right.** Build e312037 differs from it in one line only: a key registered as human may also play, as the organisers allowed.

| Task | Verdict | Sure | Time | Actions | Solver |
|---|---|---|---|---|---|
| patch-etched | correct | yes | 16 s | 14 | `nj` |
| pad-crack | correct | yes | 30 s | 26 | `jie` |
| track-short | correct | no | 184 s | 137 | `strict` |
| cone-angle | correct | no | 96 s | 81 | `nj` |
| patch-unetched | correct | yes | 22 s | 22 | `jie` |
| particle-find | correct | yes | 42 s | 42 | `nj` |
| particle-size | correct | yes | 100 s | 71 | `nj` |
| track-crack | correct | yes | 126 s | 90 | `nj` |
| gap-particle | correct | yes | 84 s | 66 | `grain` |

Notes: track-short used 137 of 150 actions, the closest to the limit. cone-angle is sent as "not sure" by design when network and formula
differ or the angle is above 10 degrees.
