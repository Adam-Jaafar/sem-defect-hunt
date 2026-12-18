# final_runner — scored runner build ac89d8c

Produced the team's best scores on patch-etched (934.62), patch-unetched (957.82) and track-short (936.39).

ac89d8c = the scored runner e312037 (menu, guard, resume, tests unchanged) with:
- `lab/` replaced by the nj lab of branch `nj/integration-v1` at 44eb2a2;
- `lab/data/live_params.json` = its `live_params_fast.json`, with `jie_column_fine_rounds` 1 (was 2) on track-crack and track-short;
- a solver `yj` (in `solvers.py`) that runs the nj preludes from the parameter "flags" (carbon coat, column alignment) and then the
  nj policy, for particle-find, particle-size, track-crack, track-short and cone-angle. The other hunts run as in e312037.

The text below is the README of e312037 and applies unchanged.

---

# Scored runs of the practice agent (bb22c08)

Measuring steps: exactly those of `bb22c08`, which was right 18 of 18 times in practice. New are only the door to the server
(`scored_guard.py`), the start program (`run_scored.py`) and the tests.

**Only after the team has agreed. Each operator has one attempt per hunt, and the clock starts at once.**

```bash
PY=../.venv/bin/python
$PY test_scored.py                      # offline, no key
$PY run_scored.py --practice            # the menu on the practice tasks, zero points
$PY run_scored.py list                  # the table of the scored hunts. Nothing can be started
$PY run_scored.py                       # REAL: choose a number, confirm with y
$PY run_scored.py rehearse pad-crack    # a practice task without the menu
```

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
