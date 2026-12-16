# V7 alignment and timing assessment

For reviewing results without installing anything, open SEM_V7_Stress_Viewer.html. Select a task and repetition, then use the frame strip or Play. The gold cross is an evaluation overlay. The search runs without that information.

## Reproducing the local study

Use the standalone engine and Python setup described in AGENT_V7.md. Each command uses a new output directory. To reuse an existing folder, keep the same conditions and check its provenance before resuming.

```sh
python -m sem_defect_hunt.v7.assessment "$ENGINE" --out baseline --browser "$CHROMIUM"
python -m sem_defect_hunt.v7.assessment "$ENGINE" --out extra --browser "$CHROMIUM" --tasks 4 5 8 --reps 4 5 6
python -m sem_defect_hunt.v7.assessment "$ENGINE" --out taper --browser "$CHROMIUM" --tasks 9 --reps 4 5 6
python -m sem_defect_hunt.v7.assessment "$ENGINE" --out stig --browser "$CHROMIUM" --tasks 9 --reps 1 2 3 4 5 6 --stig-only
python -m sem_defect_hunt.v7.assessment "$ENGINE" --out revised --browser "$CHROMIUM" --tasks 4 8 --reps 1 2 3 4 5 6 --revised
python -m sem_defect_hunt.v7.assessment "$ENGINE" --out manual --browser "$CHROMIUM" --tasks 9 --manual
```

The first 27 positive specimens form the balanced test. The later experiments include repeated seeds. Only compare matching task and seed. The evaluator configures one built-in flaw, randomizes focus and stage, leaves seeded optical offsets in place and blocks eight automatic actions. Stage and focus can be reset through the ordinary controller. The local taper control unlocks only automatic stigmation. The scoring script obtains the native reference after prediction. All thresholds are project choices and only apply to local checks.

The report archive includes scripts for the short-circuit comparison, the prepared control, and the gap checks. The gap profile method operates on 7 µm fields. It subtracts the median signal of each detector row and requires supporting ridges at both ends of the row. It leaves the preceding search unchanged. The optional profile replay is separate from the original score and from the revised controller. It was evaluated locally.

## Timing

The opt-in live command below is restricted to a newly opened unscored sandbox using the existing SEMTWIN_KEY environment variable. The program has no competition entry or answer command. Do not store credentials in the repository or the logs.

```sh
python -m sem_defect_hunt.v7 --sandbox --sync-waits --out timed_session
```

The first wait settles the stage. Later requests round the required interval up to a 50 ms boundary. The elapsed instrument time still has to cover a complete sweep plus the guard interval. Compare wait count and total wall time before changing dwell or resolution. The additional --revised option enables the wire and gap retries and the experimental taper calibration. The profile replay, manual alignment and short-circuit tests stay separate.
