# H2 frozen Human PPO evaluation

Use two independent Linux workspaces at the H2 revision. The parent is [H1 at 5d37f88](https://github.com/YimingWangMingle/Myo-NMI/commit/5d37f88e281369a0db0f72453a7632cedef8d951). See [H1 setup](REPRODUCE.md) and [C2 setup](C2_REPRODUCE.md) for the original simulator and asset requirements. The [aggregate report](experiments/H2/RESULTS.md) belongs to this run. The published code omits private assets, episode records and films.

## Inputs and locks

On each machine, place this checkout in `src` inside an empty dedicated workspace. Set `H=A` or `H=B` and export it. Set `C1_BASE_ENV` to the existing simulation environment script and `H1_REF` to the original local H1 selected folder. Use the H1 binary of `interval.so` beside `interval.cc` on the same platform. Keep H1 and C2 unchanged. The H2 scripts require ordinary Python assertions. They never invoke a trainer, an optimizer, an old scheduler or a formal test loader.

| Read-only H2 input | Original private file |
|---|---|
| seed/h1_selected.npz | H1 A results/selected/human.npz, frozen after 7,995,392 additional steps |
| seed/nominal.npz | C2 seed/nominal.npz |
| seed/physics.json | H1 seed/physics.json |
| seed/train.npz and seed/wide.npz | H1 results/starts banks |
| seed/challenge.npz | Original C2 challenge bank |

The H1 training seed is an older policy. The input digests in `h2core.py` reject it. The original 30 formal starts remain outside H2. The loader allowlist includes only the three banks above. A fixed NumPy generator (5601) draws four of the 16 training sources in each of six stride-fraction bins after sorting by source. All 60 selected sources and state digests must be unique. Each machine must reproduce the same `identity.json`. The original selection and cross-machine verification manifests pin the Human digest. No evaluation result enters model fitting.

## Running the preflight

Execute in the workspace root. On each host, first run the following command.

```bash
bash src/h2.sh check before
```

On B, run these two commands sequentially in tmux. Preserve the log.

```bash
bash src/h2.sh period
bash src/h2.sh test
```

Copy only B's `results/wave.json` and `results/smoke.json` into A's results directory with the authorized relay. Confirm identical identity digests before proceeding. Run on both machines.

```bash
bash src/h2.sh lock
source src/h2env.sh
python src/test_h2.py
```

Verify the same `locked.json` digest on both hosts. Never change locked inputs or source files to resume a queue. Use a new workspace for a revised protocol.

## Execution

```bash
bash src/h2.sh start background
bash src/h2.sh archive background stream
bash src/h2.sh status
```

A verifies all 24 Normal Passive records against H1, then runs the other Passive capacities, the separate challenge group and the active E2 cells. B repeats one completion and one fall without adding samples. It evaluates the 480 calibration episodes and commits `choice.json` using only those records. Both machines then run disjoint 16-episode shards of the remaining wide matrix. One worker owns one model. The pool is limited by affinity, quota, memory and an eight-worker cap. Use separate terminals or a coordinator to start these scripts. The coordinator only relays files and lease decisions. No cross-server secrets are needed.

To transfer an unclaimed shard, invoke `bash src/h2.sh lease A` on B and relay the returned nonnegative integer to `bash src/h2.sh receive NUMBER` on A. On an idle A run `bash src/h2.sh extra background`. Reverse the letters to transfer in the other direction. Keep the lease files across restarts. A return value of -1 means no transferable local work. Never run two pools on one server. Create `STOP` in the H2 root to halt the run. After a deliberate restart, clear the H2 stop marker and run `bash src/h2.sh resume background`. An intact result, including any fall, is a cache hit. Failed checks trigger a bounded retry. Exceptions and actual launches are recorded independently of outcomes.

## Signal and data conventions

The 67-component human input retains speed feature 1.25, the original path history and sensor order. The target is 0.90 m/s. The controller runs at 50 Hz and the physical model at 1,200 Hz. Each episode has exactly one reset. Only the active gain of glutmax and hamstrings on each side changes. Capacity arrays use L/R. Actuator, foot, torque, transfer and power arrays use R/L. The movies explicitly reorder the channels. The control index runs from 0 to 4499 at most.

The shared open-loop sine has a 0.5 N·m peak. The median of right-contact stride intervals on training Passive trials gives the period. The sign is fixed from the projection onto right minus left device angular velocity. The measured period was 1.02 s and the sign was −1. Phase uses current and past contact onsets. A right contact anchors cycle zero, a left contact anchors half a cycle. Between events the same clock runs open loop. Same-side and adjacent-event filters use 0.5 and 0.23 cycles. Startup and gaps longer than 1.25 cycles count as fallback. The historical Nominal network consumes only the original device observation. Every active output passes the original startup ramp, 4 N·m cap, 32 N·m/s command slew limit and hip protection.

A 20 s shared prefix and 1 s blend precede the E3 alternatives. Left and right gains use 1.35 and 0.65 normalized to unit RMS. Lead and lag shift phase by ±0.065 cycles. The locked selector excludes severe violations. It ranks strict passes, completions, coverage of at least ten pairs in every relevant condition, equal-condition mean reduction vs Phase, total coverage and fixed column order. Passive is excluded. The capacity lookup reads the current loss pattern. The swapped diagnostic reverses its input only. E3 tests a lookup in a small library.

Each compressed trace contains the full-precision initial and subsequent 50 Hz qpos vectors, actual timestamps, pose, contacts, device signals, phase and fallback, normalized requests, protected commands, measured motor torques, hip moments, motor and hip powers, shield flags, gaps, L/R set and read-back capacity, interval integrals and per-muscle contributions. The original bank retains the complete reset state and history. The 26 individual muscle contributions use float32 for storage. Group and total integrals use float64 at every physical step. Per-step work is integrated before downsampling. The hip moment is the cuff force projected about the anatomical hip axis on the human body at 50 Hz. Passive interaction remains present. Motor power is averaged within each interval. Positive and negative work are accumulated separately at 1,200 Hz. The complete time series through the actual terminal state is retained.

## Audit and export

When all leases are complete, stop the archive stream by creating `results/pack.end` and let it close. Preserve its log. On both machines execute the following.

```bash
bash src/h2.sh verify
source src/h2env.sh
python src/h2audit.py
```

On B run `python src/h2safety.py` after selection and transfer its screened.json into A's results folder. This read-only diagnosis locates strap breaches in the original traces. All five candidates were disqualified in all four states. The fourth film therefore identifies the failed selection and displays the synchronized Passive and Phase reference trials only. The lookup comparison and the swapped-input effect are unavailable.

The initial training-source diagnostics retained digests and metrics. To materialize their missing trace files copy the original B `results/pre` to A and run `python src/h2extras.py` once on A. It verifies every trajectory digest against the original before accepting the file. These 40 technical repeats never enter the matrix. Relay B's records-B.json, checked-B.json, work-B.json, B.before.json, B.after.json, crosscheck.json and choice.json into A's results directory. Run `bash src/h2.sh analysis tables` on A. Copy each remote trace named in `results/report/media_inputs.csv` to the other host under `results/foreign/ID/trace.npz` when needed. Transfer selection.json, selected.json and conditions.csv to the same report directory on B. The renderer verifies trace digests.

```bash
# A
bash src/h2.sh analysis
bash src/h2.sh render background capacity assist failure
# B
bash src/h2.sh render background context
```

Render only after the simulation pools close. Relay the completed B video and its JSON to A's report/videos folder. On A run `bash src/h2.sh render meeting`, followed by `bash src/h2.sh analysis finish`. Offline OSMesa playback uses recorded poses, with no new integration or torque replay. The first film contains three labelled excerpts at 17–27, 50–60 and 72–82 s. The next three files are uncut synchronized 90 s comparisons. A fall freezes at its true last state. The fifth file shows a median-time failure at half speed followed by a labelled freeze. FFprobe checks timestamps and format. FFmpeg decodes every frame.

For each server run `bash src/h2.sh archive finish`. Copy its archive directory under a separate local host name, plus the combined report, meeting ZIP and handoff checksum list from A. Verify `SHA256SUMS` and the per-volume content hashes before considering the private backup complete. The server volumes contain the private assets needed alongside the original simulator environment. The private report directory contains the case-level and aggregate CSVs, choices, plots and media. The public copy contains only scripts, these instructions, aggregate findings and sanitized figures.

The paired endpoint is the mean of individual percent reductions, conditional on two strict passes and an absolute speed difference no larger than 0.03 m/s. The 20–90 and 50–60 s windows repeat the speed and distance check. Full performance denominators include all failures. Each condition uses separate 10,000-resample percentile intervals with seed 5601 when at least ten pairs qualify. A positive development signal additionally requires no reduction of strict passes, no increase in falls or paired speed error, and no serious violations. All starts come from one motion record. The protocol cannot establish clinical, metabolic or independent test performance.

## Optional relay and backup check on the coordinator

Run `python src/h2relay.py` at the local workspace root after both server dispatchers and archive streams start. The relay requires Python 3, rsync, SSH and two existing trusted SSH aliases. It expects the server workspaces to be named `h2` relative to the remote login directory. Keep an untracked `ops/links.json` outside the checkout. Map A and B to their respective SSH argument lists, with the alias last. Supply authentication through the existing SSH agent or multiplexed connection. The relay does not store passwords. It moves only unclaimed shards, uses a persistent handover ticket and copies completed archive volumes at four-minute intervals. The private control marker `ops/end` ends the loop. Make a last incremental copy after the two final archives are complete.

Use `Archive/A` and `Archive/B` for the two private volume directories. Place the combined `report` folder, `H2_meeting.zip` and `handoff.sha` together in `Delivery`. From the coordinator root, run `python src/h2backup.py` to verify every volume and enclosed file, ensure exact 1,308-case manifest coverage, compare meeting ZIP members with the originals and write the verification record. Restore each host by extracting that host's verified volumes to its own empty directory. Retain the original H1 and C2 simulator assets separately.
