# PaperSuite-v2 and PaperSuite-v3

This shared single-worker protocol is an adaptation. Historical results from
other schedules retain their separate labels. The first CO8 integration
smoke used v1 and an AC learning rate of 3e-5. v2 uses the project's 1e-4
base for both Dreamer optimizers. No historical budgets, seeds, or vendor
code were modified. The project selected the eight-method table on 2026-12-22.

## Clocks

Use `scripts/run_paper_suite.py --suite coom --method arrow --dry-run` for
resolved settings. Each block collects exactly the declared decisions and
then performs the declared number of world model and imagined AC updates.
Each column contains a single task. The reset bit marks its episode's first
executed action. Store the post-action frame, previous executed action,
scaled training reward and continuation bit. Native Procgen returns the
next episode's reset image at termination. Store the last available
pre-terminal image for that terminal action, and consume the pending reset
once. This differs from the historical reset alignment. Record Atari no-op
frames separately and log raw returns on all three suites.

Use `smoke` for two short blocks per task with eight-decision capped evaluation.
`verify` removes that evaluation cap. Neither is evidence of comparative
performance. The proposed `pilot` uses 90 blocks of 16,384 decisions per Atari
and CoinRun task or 25 blocks of 8,000 per CO8 task. See [CO8](coom_co8_rgb64_v1.md).
Every boundary evaluates all seen tasks with separately seeded environments,
deterministic actions, no model updates and restored training RNGs. Metrics
use acquisition minus final per task. Report COOM success separately. All
inference snapshots omit optimizer, replay and RNG state and cannot resume.

## Methods

- DV3 uses FIFO. ARROW uses two equal FIFO and LTDM buffers and selects
  once per minibatch. Shared baseline capacities are fixed in the preset.
- [Dream Rehearsal](dream_rehearsal_arrow_matched_v1_atari.md) uses bounded
  LTDM and the existing graded actor-only loss. Full pilot cadence is 50
  updates per old task per 2,000 decisions. Smoke cadence is one per 16.
- ER, EWC and PackNet are project implementations based on the
  [DreamerV3 continual controls](https://github.com/object814/Compositional-Continual-Learning-Benchmark/tree/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/dreamerv3).
  They share the encoder, dynamics and decoder, with fresh per-task reward,
  continuation and actor-critic heads. Routing uses nearest mean 8×8 RGB
  features from training only, updated on the first two observed frames and
  fixed thereafter. Old-task replay labels are confined to training.
- ER reserves 2.5% of global trajectory slots per old task, at least one slot,
  sampled uniformly from the retained FIFO at a boundary. The current FIFO
  shrinks accordingly. Use a random past task for one quarter of the model
  batch, with frozen historical heads. Controller training uses current samples.
- EWC uses squared minibatch gradients of the world-model objective on the
  shared backbone as a diagonal empirical Fisher proxy. Store a snapshot
  per task and use a quadratic penalty with coefficient 5,000. Count Fisher
  batches separately.
- PackNet keeps the largest-magnitude quarter of free weights per tensor,
  recovers those weights on current data using an extra 10% model updates
  (at least one), and freezes them. One-dimensional parameters remain shared.
  Reset optimizer moments when ownership changes. Inference masks exclude
  free weights and later allocations. Count recovery separately.

## Provenance

Reuse the project's Procgen adapter from commit
`c10ee1397b30d360b6f466510dd7b6734a2e02e9` and pinned Procgen build.
No external code or game assets have been copied from the comparison
repositories. The Dreamer stack remains the project-maintained MIT vendor
at its documented commit. Results require a clean, fetched, pushed checkout.

## AWM-AutoRoute and discrete PWM

AWM-AutoRoute uses the original v4 two-frame router, private actor bank,
shared prediction heads, projected memory gradients, consolidation with
rollback, and all four candidate widths. Use the existing ARROW model,
component updates, pruning and loss functions. Selection and compression
use disjoint training-only validation cohorts and oracle routes. The held-out
evaluation cohort is always routed automatically. The shared adapter runs
in FP32 and explicitly resets an episode. This changes the execution clock
relative to the historical BF16 NextStep trainer. The smoke profile reduces
consolidation and candidate recovery to one update each. Use Python 3.10
and ALE 0.8.1 for the COOM trainer import. The Atari and CoinRun workers
use ALE 0.11.1 and Gymnasium 1.1.1 in their own environment.

The [progressive PWM implementation](https://github.com/object814/Compositional-Continual-Learning-Benchmark/tree/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/pwm/tdmpc2/progmoe_training)
motivates a fresh discrete variant. It adds four dynamics experts per
task, freezes prior experts, uses task-conditioned weights on each acquired
prefix, and learns a shared RGB encoder and output and task-specific
reward, termination, twin Q and policy modules. Training uses latent
consistency over multiple steps with reset masks, scalar reward and TD
regression, termination classification and a categorical entropy-regularized
policy. Use a fixed-seed categorical elite planner for evaluation. The same
two-frame prototype classifier as the controls selects the prefix and heads.
No future demonstrations are used. This differs from the original Gaussian
planner, multimodal inputs and distributional heads. Record model/critic
updates together, policy updates and candidate transitions separately.
Never label this variant as a reproduction of the continuous-control results.

## GPU hosts with an intermittent GitHub connection

The default launcher fetches origin directly. When the accelerator host
cannot reach GitHub, use a connected checkout of the same branch to fetch
GitHub immediately before the batch. Check that its clean HEAD equals the
remote-tracking commit and that origin is the project GitHub URL. Create a
Git bundle of that exact branch relative to a common ancestor and transfer
it via SSH. The accelerator host verifies the bundle, fetches the relayed
GitHub ref, fast-forwards its dedicated checkout and runs with
`--upstream-bundle` pointing to that file. Each worker verifies the bundle
again, requires the advertised ref to equal HEAD, checks the upstream relation
and records relay hash and age. Never create a bundle from a local-only ref.
A relay expires after ten minutes. Repeat the GitHub fetch for another batch.

## v3 CNN contract

In the v2 reduced-width smoke on revision `b789a53`, all seven controls
completed the three courses. AWM-AutoRoute failed before interaction because
the task projector requires 4,096 features and the depth-8 CNN supplies
1,024. These failed attempts are separate evidence. v3 sets CNN depth 32
for every smoke and verification cell, retaining reduced MLP/GRU widths
and short budgets. The pilot already used depth 32. No projector or vendor
check is relaxed. The v3 matrix must be rerun on one revision.

Use `python scripts/audit_paper_suite.py runs/three_benchmarks_20261222/check4`
to verify a complete matrix of named `<suite>-<method>` directories against
the raw ledgers. It checks eligibility, seeds, task order, training and
evaluation budgets, method-specific extra work and raw retention.

## Running and re-evaluating one cell

Use Python 3.10 from the project root. Install `-r requirements/coom.txt`
in a dedicated virtual environment for COOM. For the other suites use
`python -m pip install -e '.[atari,procgen]'` with the pinned Procgen
source or the matching prebuilt project environment. Preserve the original
native build metadata and runtime lock before a campaign. The launcher
requires an unused output directory and records a separate manifest per cell.

```bash
python scripts/run_paper_suite.py --suite coom --method awm --profile verify --output runs/verify-awm
python scripts/run_paper_suite.py --suite coom --method awm --profile verify --evaluate-from runs/verify-awm/inference.pt --output runs/reread-awm
```

The second command strictly restores the matching task bank, compressed
widths, classifier or masks as applicable and evaluates the final policy on
the original evaluation seeds. The two runs use separate output directories.
The saved model is for fixed-policy inference only. Re-evaluation of a saved
model does not supply another independent seed. Smoke and verify always use
short training schedules. Do not infer final paper performance from them.

For a diagnostic, append `--trace-task 0` to the verify snapshot command
with a separate output path. This runs only the chosen task, twice in each
of two fresh working directories. It records SHA-256 digests of the RGB
inputs, executed actions, routes, rewards and frame deltas. Use this to
locate differences between first and subsequent simulator starts. All four
episodes are separately counted, excluded from scores and have no updates.

For a strict fixed-input comparison add `--check-actions` to **both**
verify commands above. At the last boundary it writes compressed uint8
observations, actions and inferred routes for each held-out episode in
the ignored run directory. The second process runs its own live episodes,
then checks each policy output on the recorded inputs in order, with a
fresh policy state per episode. A checksum mismatch, missing decision,
different action or different inferred route fails verification. Never add
these observations to training or commit them to Git. The offline policy
calls have their own counts and no simulator interactions. Live episode
differences must be reported separately, even when every offline decision
matches. This matters because [ViZDoom 1.2.4's tests](https://github.com/Farama-Foundation/ViZDoom/blob/1.2.4/tests/test_gymnasium_wrapper.py#L24-L40)
identify animated textures as a possible source of same-seed rendering
differences. A match in this check establishes behavior on the observed
inputs only.

## Replay storage checks

At the end of online training for each task, verify physical tensor storage
against the resolved replay budget. The payload includes observations, actions,
rewards, continuations, first-action flags and int64 task IDs. Log the byte
counts for both online and post-boundary allocation, each buffer's valid
slot contribution in aggregate, task lookup tensor bytes, LTDM priority counts
and a shallow estimate for priority tuples and their values. This estimate
excludes list containers, Python allocator overhead and working memory and
can count shared integers more than once. Distinguish replay, optimizer,
model, mask and Fisher storage. ER creates one historical quota by copying
data at a boundary. Source and copy coexist during evaluation. At the next
task the current FIFO shrinks by that quota before any online sampling.
This temporary storage increase is reported separately. Earlier executions
before this instrumentation recorded the configured payload only.

The isolated launcher imports the maintained ARROW modules. For fixed-input
tests exercising those modules, give the test process the same module path.

```bash
PYTHONPATH=src:scripts:tests:third_party/arrow/Code/ARROW_and_DV3/Atari python -m unittest test_paper_suite test_paper_snapshots test_suite_coinrun
```

## MUSA execution of the PaperSuite-v3 pilot

The optional `--device musa` binding uses one visible Moore Threads device per
process. Set `MUSA_VISIBLE_DEVICES` to its physical index. Run from source using
the MUSA image's Python 3.10, torch and torch_musa 2.11.0.post1, SDK 5.2,
and the matching driver. Keep the PyTorch 2.3 CUDA installation separate.
Use two isolated environments that inherit the MUSA runtime. Install the
existing benchmark pins without replacing the image's torch build. Keep COOM
and the ALE 0.8.1 import in one environment and ALE 0.11.1 and the project
Procgen build in the other. Use headless OpenCV 4.11.0.86. Record the package
inventory, physical device, driver, SDK and backend math flags in the manifest.

This changes the compute backend and PyTorch release. Preserve the same
training and evaluation clocks, data types, seed lists, replay allocation,
task order, routing and optimizer settings. Save and restore the visible MUSA
generator during evaluation and compression trials. Report peak allocator
usage separately for MUSA. A run remains a pilot, with accelerator and build
reported by unit. Do not assume matching stochastic traces across platforms.
Check target-device smoke training and evaluation before assigning a pilot.
When testing concurrent runs, assign distinct process directories and seeds
or cells, and compare end-to-end throughput including environment interaction.

With muDNN 3.4 on S4000 the initial three AWM smoke attempts at
`e45baa38860cad8b03624a98546cba35081dbc5d` failed on FP64 sort.
A fixed input also reproduced unsupported double-precision argmin for three
routes. Transfer only the cumulative means for the at-most-two probes to CPU
on MUSA. Keep torch FP64 argmin with the first eligible index winning ties.
Compute diagnostic margins from the already logged double precision values.
Score accumulation, actor selection semantics and the training budget are
unchanged. Check ties and a second-frame gap of 2^-29 on both backends.
