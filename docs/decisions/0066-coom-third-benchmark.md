# 0066 — Add COOM to the paper benchmark plan

2026-12-22. The user selected COOM as the third benchmark. CO8 and the RGB64
preprocessing below are the proposed implementation choices.

## Scope

Start with the eight distinct objectives in [CO8](../protocols/coom_co8_rgb64_v1.md).
This adds first-person navigation and control with changes in objectives and
button effects alongside Atari's separate games and CoinRun's cumulative variants.
Keep a single environment adapter for every method. Preserve each earlier
benchmark's native actions, task order, budgets and result provenance.

## Consequences

The [paper plan](../experiments/AWM_AUTOROUTE_PAPER_PLAN.md) tracks this extension
separately. The user approved the eight methods in section 2.4. The
[PaperSuite-v3](../protocols/paper_suite_v2.md) schedule and adaptations
are registered as execution checks. Formal budgets and seeds await review. The existing 57 training units retain their original definition.
An external method that selects parameters by task ID requires a separate
task-aware diagnostic or a documented inference mechanism for the main comparison.
No change to the maintained AWM-AutoRoute v4 router is implied.
