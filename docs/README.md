# Documentation

| Guide | Purpose |
| --- | --- |
| [Training code](TRAINING.md) | Datasets, diagnostics, optimization and checkpoint selection |
| [Cluster training](CLUSTER.md) | ORCD environments, supervised training and PPO operations |
| [Misty self-play](MISTY_SELFPLAY.md) | Native setup, sharded source games and continuation labels |
| [Misty reranker](MISTY_RERANKER.md) | Collection, fitting, evaluation and result downloads |
| [Obscuro P0 audit](obscuro_parity.md) | Paper-to-code gaps, frozen baseline evidence and open integration gates |
| [Obscuro contract draft](obscuro_contract.md) | Proposed mathematical/API boundary for Jesus and Akshat |
| [Obscuro fixture specification](obscuro_fixtures.md) | Independent expected cases for the oracle and later integration checks |
| [Obscuro P2 reference](obscuro_p2.md) | Implemented KLUSS continuation/supplementation reference, 52 P1/P2 tests and remaining native-integration limits |
| [Obscuro stage ledger](obscuro_stage_progress.md) | Gated P3 onward implementation, recursive reviews and remaining native/strength gates |
| [Fresh roots and KL gadget](obscuro_fresh_roots_kl.md) | Optional fresh 64+64 root sampling and KL soft root gadget (flags, math, tests) |
| [Wide AdamW](WIDE_ADAMW.md) | Isolated wide PPO optimizer comparison |
| [Thirteen-policy PSRO](PSRO_THIRTEEN_5000.md) | Prepared population, submission and recovery |

Slurm launchers and cluster setup scripts live in [`jobs/`](../jobs/README.md).
Experiment records live alongside these guides:

| Record | Contents |
| --- | --- |
| [Experiment history](EXPERIMENT_HISTORY.md) | Supervised experiments and accumulated findings |
| [RL experiment history](RL_EXPERIMENT_HISTORY.md) | PPO, population, search and challenger results |
| [Obscuro/Misty log](OBSCURO_MISTY_EXPERIMENT_LOG.md) | External-engine experiments and server campaign notes |
| [Cleanup recovery index](CODE_CLEANUP.md) | Source snapshots, retired code and recovery instructions |

The [experiment package guide](../experiments/README.md) identifies the current
Misty workflow within the larger historical recipe catalog.
Package README files stay beside the code they explain.

- [Native Obscuro integration](obscuro_p7_integration.md): corrected native
  aggregation/scope, experimental private-wire bot, verification and resource limits.

- [Integrated Obscuro runbook](OBSCURO_RUNBOOK.md): current command, merged backend, tests and explicit parity qualifications.
