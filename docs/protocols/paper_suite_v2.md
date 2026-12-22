# PaperSuite-v2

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
