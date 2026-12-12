# Final report outline: lastMinutefoggies (6.7980 Fog of War chess)

Detailed outline that follows the course template section by section
(Abstract, 1 Introduction … 7 Conclusion, AI Use Statement, Individual
Contributions, References, Appendix). Every number below was taken from a
file in this repository; the source is given next to it so it can be
re-checked before it goes into the report. Items marked **[verify]** are
inferences or mappings I could not confirm from the repo alone.

Snapshot date of the arena numbers: 2026-12-11 ~14:45 UTC.

---

## Abstract (draft points)

- **Bot:** lastMinutefoggies. It is a from-scratch-integrated reimplementation of
  **Obscuro** (Zhang & Sandholm, arXiv v2) on top of the open-source **Misty**
  engine. It runs native (Rust) belief tracking and a native GT-CFR-style
  growing search tree with Stockfish 14 leaves. On top of that it adds a
  **19.7M-parameter transformer opponent model** that turns the uniform belief
  into a weighted posterior over hidden boards.
- **Path:** a month of end-to-end learning first: supervised CNNs, PPO, and a
  23-policy PSRO population. Every learned policy lost ≥ 93% of games to Misty's
  search. We then switched to search, audited Misty against the Obscuro paper,
  closed the gaps, and spent most of the remaining effort on systems: about
  1,000× more search nodes per move, then belief memory and time.
- **Results:**
  - Final submission (arena v9, local v15): 35 W / 1 D / 22 L (61.2%) over 58
    rated games, rating 1730 (peak team rating), rank 27 of 65 at the snapshot.
  - Over the whole arena: 380 W / 14 D / 332 L in 726 games across 8 uploaded
    versions.
- **Main lessons:**
  1. In FoW, search over a belief state beats every learned policy we trained.
  2. After parity, the bottleneck was systems (nodes/s, memory, time
     management under the arena's gVisor sandbox).
  3. Belief quality matters more than compute; the opponent model cut
     "capture into a hidden defender" repeats from 23/38 to 12/38.
  4. 20-game matches can only detect very large effects. Most component
     ablations stayed inconclusive.

---

## 1 Introduction

- **Fog of War (dark) chess:** you see only the squares your pieces can move
  to. There is no check and no checkmate: the game ends when a king is
  captured. Course rules come from the referee (`referee.py`: observations,
  pseudo-legal moves, terminal "King capturable", threefold repetition).
- **Competition setting:**
  - Course arena at 6s890.lids.mit.edu, Elo-rated round robin against other
    teams' bots.
  - Clock 180 s + 2 s increment, 1,000-ply cap.
  - Each bot is a ZIP built on the server (`build.sh`, offline, 300 s build
    limit) and run in a **gVisor sandbox with 2 CPUs and ~4 GiB memory**
    (sources: `docs/OBSCURO_SUBMISSION.md`, `OPTIMIZATIONS.md` benchmark C).
- **Central challenge:**
  - The bot must act on a probability distribution over possible true boards.
    That set is huge: we cap it at 466,844 states.
  - Opponent threats are often unseen. Our own losses are dominated by "piece
    or king lost to an unseen attacker" (Section 5.4).
- **Team objective:** a superhuman-style FoW agent. The concrete plan was
  "first reimplement Obscuro faithfully, then improve it".
- **Contributions (to list in the intro):**
  1. A documented negative result: end-to-end RL (supervised → PPO → PSRO,
     ~250k training games on a GPU cluster) did not produce a competitive agent.
  2. A paper-to-code parity audit of Misty against Obscuro: an 8-step audit-and-fix process
     (spelled out at the end of §2), with an independent exact solver for tiny
     games and fixes to the native solver.
  3. Systems work:
     - 1,369 → ~1.0–1.5M search nodes per 5 s move.
     - Rust search tree, in-process Stockfish, a syscall-free clock under gVisor.
     - Belief storage as a shared history tree.
  4. A transformer opponent model used as a likelihood over belief states,
     integrated through fresh/carry-weighted root sampling and a KL root gadget.
  5. Time and robustness engineering: belief repair, emergency time,
     carry-over caps, prefetch during the opponent's turn.

---

## 2 Background and Relationship to Obscuro

- **Obscuro (Zhang & Sandholm 2025, arXiv v2; PDF at
  `docs/papers/obscuro_paper.pdf`):**
  - Belief = the set of histories consistent with our observations.
  - Search: subgame solving over a constructed game with KLUSS scoping,
    growing-tree GT-CFR with PCFR+.
  - Root gadgets: Resolve/Maxmargin, with reach "gifts".
  - Carry-over of the previous tree (C.1).
  - Stockfish 14 depth-1 MultiPV leaf values, normalised with tanh(cp/600)
    (C.5).
  - C.8 purification of the final strategy.
  - Paper configuration: 256-root target, 5 s search, 1 solver + 2 expanders,
    ~1.07M nodes per move on a 6-core desktop (Appendix D).
- **Misty** (github.com/brianhliou/misty, upstream `5ba2c31`, GPL-3.0-or-later,
  vendored in `vendor/misty/`):
  - Open-source Python/Rust Obscuro-inspired engine (profile v1.6).
  - Rust belief tracker and search tree, 0.5 s solver, 500k belief cap.
  - Our base. The license is preserved in `vendor/misty/LICENSE`.
- **Public JS Obscuro** (`opowell/obscuro-chess` @ `008841f`): evaluated only as
  an opponent. Misty beat it 15–1 (Section 5.3). Not used in our bot.
- **Another team's presentation ("Search at the root" deck):** the source of
  two ideas we tested and later shipped:
  - Fresh 64 + 64 root sampling.
  - The KL soft root gadget with λ = 0.15. Their ablations: −87 Elo for
    inheritance instead of fresh roots, −115 Elo for Resolve/Maxmargin instead
    of KL.
  - Their oracle experiment, "+120 to +300 Elo for a better belief vs +22 Elo
    for doubling think time", motivated the opponent model.
  - Credit them explicitly (`docs/obscuro_fresh_roots_kl.md`,
    `docs/opponent_model_report/OPPONENT_MODEL_REPORT.md` §2).
- **Explicit statement for the template:**
  - Our final bot **is based on Obscuro via Misty**.
  - **Retained from Misty:** the Rust belief and tree code base, the profile
    structure, the course adapter, Stockfish leaves.
  - **Modified:** solver semantics per the paper (the parity steps at the end of §2), evaluator
    (SF14 + tanh/600), carry-over, purification, native search rewritten in
    Rust with our own tree.
  - **Added:**
    - The tournament driver and time management.
    - All systems work.
    - The belief-tree storage.
    - The opponent model and its integration.
    - Fresh/carry-weighted roots and the KL gadget, ported from the other
      team's idea.
  - **Developed independently before this:** all learned policies (Section 4,
    phase 1).
- **Other background to cite:**
  - PPO (Schulman et al. 2017).
  - PSRO (Lanctot et al. 2017).
  - ZS21 (Zhang & Sandholm 2021, DarkChess subgame solving, Appendix D.1 for
    the 600 cp scale).
  - Leela Chess Zero smolgen.
  - The Muon optimizer.
  - Stockfish 14 + NNUE `nn-3475407dc199`.
  - ONNX Runtime.

### What Misty already had from Obscuro, and what we had to add

Source: the audit of Misty v1.6 at upstream commit 5ba2c31 against the paper
(`docs/obscuro_parity.md`, "What the actual native v1.6 profile does" and the
paper-to-code table), plus Akshat's measurements (`docs/obscuro_akshat_results.md`).
"Partial" means the machinery existed but did not compute what the paper
specifies.

| Obscuro component (paper section) | Misty v1.6 as we found it | What we did |
|---|---|---|
| Belief over boards consistent with our observations (C.1) | **Had it**: Rust belief tracker, capped at 500,000 boards (silently approximate when capped). Uniform weights | Reported when the belief is exact vs capped. Made the native belief 3.4× faster. Added sampling at the cap, recovery and repair after a contradiction. Later: model weights and the shared history-tree storage |
| Histories with our own observations and moves kept apart (B.1) | **Partial**: history hashing existed; new roots started with an empty history | Persistent histories with private observations and own moves, stable ids across turns |
| Searching a sample of root boards, at least 256 (C.1) | **Partial**: uniform sampling without replacement, but **32 roots** | 256-root target. Retained histories first, then top up (not capped at the target). Later: fresh and model-weighted sampling |
| Carry the previous search over to the next move (C.1) | **Machinery present but switched off** in v1.6 (`carryover_subtree=False`). Its "previous values" came from an evaluator fallback | Built real carry-over: the next turn's tree comes from the old tree, in Rust. Later capped at 5,000 histories for time |
| Re-solve only the relevant part of the game: KLUSS (B.2, C.6) | **Partial / wrong**: the knowledge search mixed tree edges with infoset edges and used an off-by-one depth (≤ k+1, not < k). The keep-set only limited *expansion*; excluded nodes still got solver updates | Correct construction; excluded nodes cannot affect the solve |
| Frozen blueprint, separate from solver state (B.2, C.1) | **Mismatch**: warm restarts kept regrets from a different subgame. Values were keyed by board placement, so two histories with one board overwrote each other | Immutable blueprint snapshots, per-infoset values and reach, explicit reset rules |
| Reach gifts (C.2) | **Missing** (code comment deferred it; a global margin stood in) | Implemented. Native gift scale fixed (it was ~8× too small) |
| Resolve gadget (C.3) | **Approximate**: a per-sampled-world follow/exit helper; only the root-probability formula matched the paper | The full gadget over opponent infosets, checked against the exact tiny-game solver |
| Maxmargin gadget and the continuous switch (C.1, Fig. 10) | **Mismatch**: greedy worst-world weight and an optional hard switch | Explicit Maxmargin game sharing one continuation tree with Resolve, and the paper's continuous blend. The final bot replaces both with the KL gadget (from another team's results) |
| Solver: predictive CFR+ over the subgame (C.7) | **Had a native PCFR+ core**, but each root visit updated a shared infoset immediately, so the result depended on root order | Full counterfactual passes: freeze, sum over all histories of an infoset, update once. Opponent and chance reach only. Full-width reference with Nash gap. Zero-reach partial pruning (C.6) |
| Growing tree while solving: one-sided GT-CFR (Section 3.3, C.4). **Our final bot uses it** | **Had a GT-CFR-style loop**, but capped at 2,000 expansions per move, single-threaded, with a documented expansion-starvation defect | Full one-sided GT-CFR as in the paper: PUCT-style expansion alternating the exploring side, new infosets initialised at the best evaluated child, uncapped growth to 1.5M nodes, starvation tests, 1 solver + 2 expander threads with the solver releasing the GIL (paper Section 3.4). The tree was rewritten in Rust |
| Leaf values: Stockfish 14 depth-1 MultiPV, tanh(cp/600) (C.5) | **Partial**: Stockfish leaves, with scale 500, not pinned to SF14 or its network | SF14 with a pinned network, one parent call, scale 600. FoW-only moves handled explicitly. Later in-process and patched for the sandbox. Fixed a native bug where leaf values were always 0 (swapped arguments) |
| Last-iterate strategy and purification at commit (C.7–C.8) | **Partial / mismatch**: renormalised removed mass instead of giving it to the top action; ignored stable actions beyond the 2nd rank; mixing off by default | Paper rule: top action plus up to two stable actions, removed mass to the top, seeded sample. Native commit (30 s → 0.03 s) |
| Move sent = move the solver chose | **No**: Misty's own guards (material commit guard, catastrophe pruning) could override it. One guard caused certain king losses in 11 reproduced positions | The bot sends the solver's move; no veto, opening book or fallback |
| Paper's compute scale: 5 s, ~1.07M nodes per move | Misty ran a 0.5 s solver with 32 roots | 1,369 → ~1.0–1.5M nodes per 5 s move (Mac); 834k in the 2-CPU gVisor sandbox |

**Parity status, stated precisely (use this wording):** every main technique of
the paper is implemented and connected in the final bot (KLUSS subgames,
carry-over, gifts, one-sided GT-CFR with PCFR+, 1 solver + 2 expanders,
SF14/tanh(cp/600) leaves, purification). Each was checked against an exact
reference on tiny games, and the paper's search scale was reached. **Full paper
parity is not certified** (`docs/OBSCURO_RUNBOOK.md`, "What is not yet
certified"), and the shipped bot deliberately departs from the paper in four
places:
1. The belief is capped at 466,844 boards and subsampled by weight; the paper
   keeps it exact.
2. Root sampling is model-weighted (fresh / carry-weighted) instead of uniform.
3. The KL root gadget replaces Resolve/Maxmargin.
4. Carry-over is capped at 5,000 histories for time.

Other documented gaps:
- FoW-only moves Stockfish cannot score are handled by an explicit rule.
- Paper ambiguities (first turn, initialisation) are resolved by documented
  choices.
- No large strength comparison against the published Obscuro numbers exists.

**Not from Obscuro at all, kept from Misty's own design and then removed or
bypassed:** the material commit guard, adaptive catastrophe pruning, a
"severity boost", opening-ply gadget rules and "win fast". The final bot
does not use them.

**Not in Obscuro, added by us:**
- The transformer opponent model weighting the belief.
- Model-weighted root sampling and the KL gadget prior.
- Belief prefetch during the opponent's turn.
- History-tree belief storage.
- Arena time management.

### Obscuro parity work, spelled out (use this wording in the report, not the internal labels)

The repo uses short internal labels: P0–P7 were Jesus's stages, K1–K4 were
Akshat's work packages, M0–M5 were joint milestones, and F01–F16 were test
fixtures. **The report should describe each piece by what it does**; the
labels are given in brackets only so the source docs can be found.

**Background terms (define once in §2):**
- **Belief / histories:** every sequence of hidden opponent moves consistent
  with what we have seen. A history ends in a board; several histories can
  reach the same board.
- **Information set (infoset):** a set of histories one player cannot tell
  apart. A strategy must pick the same move at every history in an infoset.
- **Counterfactual value (CFV):** the expected payoff of an infoset,
  weighted by how likely the *other* players' and chance's moves made reaching
  it. CFR-family solvers (here PCFR+, "predictive CFR+") update strategies
  from these values.
- **KLUSS (knowledge-limited unfrozen subgame solving):** the paper's rule
  for which part of the game the search re-solves each turn. It keeps the
  histories within k steps of "what the opponent might know" unfrozen and
  freezes the rest at the previous strategy.
- **Blueprint:** the strategy the search computed on the previous turn,
  frozen and used as the starting point and fallback this turn.
- **Root gadget:** a small artificial game placed at the top of the re-solved
  subgame that lets the opponent "choose" which root state they are in.
  It keeps the new strategy from being exploitable relative to the
  blueprint. The paper uses two: **Resolve** (the opponent may exit at the
  blueprint value) and **Maxmargin** (maximise the worst-case improvement
  over the blueprint), with a continuous switch between them.
- **Reach "gifts":** extra value credited to opponent roots for mistakes the
  opponent made earlier on the path. They make the gadget less conservative.
- **GT-CFR growth:** the search tree grows while it is being solved: expander
  threads add children where the current strategy wants to explore and
  evaluate them with Stockfish, while a solver thread runs CFR on the tree so
  far.
- **Purification and commit:** at the end, the mixed strategy at our root is
  turned into one move. Keep the top action, plus at most two other actions
  that stayed in the strategy's support throughout the second half of the
  search, and sample among them.
- **Paper appendix pointers used in the docs:**
  - C.1: carry-over of the previous tree and root sampling (keep 256 roots).
  - C.2–C.3: gifts and gadgets.
  - C.4: GT-CFR expansion.
  - C.5: leaf evaluation, Stockfish 14 depth-1 MultiPV with tanh(cp/600).
  - C.6: partial pruning.
  - C.7–C.8: last-iterate strategy and purification at commit.

**What the parity project was:** Misty is a public engine "inspired by"
Obscuro. Before building on it we checked, component by component, whether it
actually computes what the paper specifies. Where it didn't, we wrote an
independent slow-but-exact reference version, tested it on tiny games with
known answers, then fixed the fast native code to match.

**Step 0: audit of Misty against the paper** (Dec 3) [P0]
- Built Misty from source, pinned every version (engine commit, Stockfish
  binary and network, settings), and ran its own test suite.
  - Result: 642 passed, 2 failed.
  - We kept the 2 failures as evidence instead of regenerating the expected
    outputs.
- Wrote a paper-to-code table: for each mechanism in the paper, the Misty code
  that implements it and whether it matches.
- 18 concrete gaps found. Examples to quote:
  - Misty's v1.6 profile **turns off carry-over** of the previous tree entirely.
  - The KLUSS "keep" mask only limited which nodes could be *expanded*. Nodes
    outside the subgame still received solver updates.
  - The "knowledge" search that defines KLUSS mixed tree edges with infoset
    edges and used an off-by-one depth bound (≤ k+1 instead of < k).
  - Restarting the solver reused regrets from a *different* subgame.
  - Reach gifts were absent.
  - Resolve was a per-world helper, not the paper's gadget.
  - Maxmargin used a greedy worst-world weight and a hard switch instead of the
    paper's continuous blend.
  - Purification renormalised removed probability instead of moving it to the
    top action.
  - A late safety "guard" could override the solver's chosen move.

**Step 1: an independent exact solver for tiny games** [P1]
- A from-scratch game-theory oracle using exact fractions: minimax values,
  best responses and Nash gap on hand-built toy games.
- It never calls the production code, so it can catch errors in it.
- 25 tests.

**Step 2: reference construction of the re-solved subgame (KLUSS)** [P2]
- Builds, from explicit histories, exactly which states are kept, which are
  frozen, which neighbours stay unfrozen, and how extra root states are added
  up to the target.
- Checks that frozen parts cannot influence the solve.
- 27 tests (52 cumulative).

**Step 3: carrying the search across turns** [P3]
- Persistent histories that keep our own private observations and moves, so
  two different past situations are never merged.
- Frozen blueprint snapshots; exact values and reach for the previous
  strategy.
- Rules for when solver state may be reused versus reset.
- Check: a reused multi-turn solve gives the same values and Nash gap as
  solving the same game from scratch.
- The reviewer found and we fixed two bugs: double-counted reach when an
  infoset spans ancestor and descendant, and mutable inputs changing a frozen
  snapshot.
- 22 tests (74 cumulative).

**Step 4: gifts and the Resolve gadget** [P4]
- Gift values from the old strategy's paths.
- Alternate values for retained and new roots.
- Per-infoset Resolve weights with correct chance conditioning.
- The full play/exit gadget, solved by the independent oracle and matched.
- 24 tests (98 cumulative).

**Step 5: the Maxmargin gadget and the switch between gadgets** [P5]
- Maxmargin as an explicit game where the opponent chooses the root.
- Resolve and Maxmargin share one continuation tree.
- The paper's continuous blend between them.
- Fixed: stale gadget solutions being reused after the objective changed.
- 26 tests (124 cumulative).

**Step 6: purification and commit** [P6]
- Use the last strategy iterate.
- Wall-clock rules for which actions are "stable".
- Exact mixing; move removed mass to the top action.
- Seeded sampling.
- A trace proving the move the solver proposes is the move sent to the
  referee, with no later override.
- 26 tests (150 cumulative; 153 after integration).

**Step 7: fixing the native engine and wiring it into real chess** [P7]
- Rust solver passes now:
  - Freeze each player's strategy during a pass.
  - Sum counterfactual advantages over all histories of a shared infoset
    before one update. Before this, the result depended on which root was
    visited first.
  - Weight by opponent and chance reach only.
  - Respect the subgame boundary.
- New adapter that builds real information sets from the referee's private
  observations; Resolve and Maxmargin learn their root policies.
- Live session that carries the frozen blueprint between moves.
- Experimental bot that sends the proposal straight to the wire (no safety
  veto, opening book or fallback).
- Evaluator corrected to the paper's leaf evaluation: Stockfish 14, one depth-1
  multi-PV call on the parent, tanh(cp/600), pinned network. FoW-only moves
  Stockfish cannot score are handled explicitly, not silently replaced by
  material.
- Both original upstream test failures pass in the new build.
- Also fixed: a native bug where leaf values were always 0 because two
  arguments were swapped.

**Akshat's systems side** [K1–K4, milestones M0–M5]
- *Baseline gate and benchmarks* [M0]: pinned build, replay benchmark,
  parity matrix.
- *Solver verification* [K1]:
  - Full-width PCFR+ reference with Nash-gap measurement.
  - Counterfactual-weighted solver pass.
  - Exact-belief status reporting instead of silent truncation.
  - A referee-based oracle for game mechanics.
  - Seeded root sampling without replacement.
- *Scoped solving and pruning* [K2]: counters for nodes inside/outside the
  subgame; skip branches with zero counterfactual reach (partial pruning).
- *Tree growth and Stockfish* [K3]: tests for expansion starvation; evaluator
  semantics; a lean UCI client (3.2× faster per query, same values).
- *Parallel search* [K4]: 1 solver thread + 2 expander threads as in the
  paper, with the solver pass releasing Python's GIL.
- *Storage* [M2]: stable node ids and remapping between turns, immutable
  snapshots.
- *Native exact belief:* advance 3.4× faster; became the default backend.
- *Match runner* [M5]: colour-paired games, resumable.
  - The improved Misty (with the corrected solver pass) vs the original Misty
    scored 0.552 over 300 games, 95% interval 0.498–0.605: borderline
    significant.

---

## 3 Bot Design and Methodology

### 3.1 Architecture and decision pipeline (final bot = local v15)

Pseudocode / diagram for one turn. Entry: `bots/obscuro_native/tournament.py`,
started by `run.sh` with `--opponent-model models/opponent.onnx`.

1. **Input:**
   - Our private observation from the referee (visible squares, our pieces,
     the opponent's pieces we can see) and our clock.
   - No hidden information ever reaches the bot. AGENTS.md rule: "keep full
     hidden boards out of live actors".
2. **Belief update** (`analysis/obscuro_state_belief.py` wrapping Rust
   `CourseStateBelief`, `vendor/misty/fow_rust/src/course_belief.rs`):
   - Expand every state by every opponent move consistent with the new view.
   - Weight each child: parent log-weight + log π(move | the opponent's
     reconstructed view on that board).
   - Merge duplicate positions with log-sum-exp.
   - The **opponent model scores only the 256 heaviest states per opponent
     move**; the rest get uniform odds.
   - Cap 466,844 states, from a 0.5 GiB belief budget at ~1,150 B/state.
     Before a step that would overflow, probe growth and subsample the parents
     by weight.
   - If the belief becomes inconsistent: exact recovery → resample → repair to
     the current observation.
3. **Prefetch while the opponent thinks:**
   - After we move, a background thread computes the opponent's next queries
     after our move, in place, and scores the 512 heaviest.
   - It then pre-applies our own move to every state ("filter instead of
     recompute"), so the next belief step only filters by the new view.
4. **Root sampling:**
   - Carry-weighted: keep the previous tree's retained histories, capped at
     5,000 histories by whole root group.
   - Top up to ≥ 256 roots, half by model weight and half uniform.
   - The KL gadget prior of each root group is its summed model mass.
5. **Search** (Rust `ObscuroTree`, `analysis/obscuro_incremental_live.py`):
   - Growing tree solved with PCFR+ over the constructed subgame.
   - 1 solver thread + 2 expander threads.
   - Leaves are Stockfish 14 depth-1 MultiPV, run in-process (one private
     `libsf.so` copy per engine), value tanh(cp/600).
   - Up to 1.5M nodes at ~0.5 KB/node.
6. **Commit:**
   - C.8 purification: top action plus up to two stable mixed actions when
     Maxmargin mixes. Seeded sample.
   - Across 1,839 logged local moves, pmax was 1 every time, so in practice the
     search's top action was always played.
   - No post-hoc move veto, opening book or fallback bot in the proposal path.
7. **Time management:**
   - Fixed plan: budget = min(5.5 s cap, clock/20 + 0.8·inc) − belief time −
     learned overrun.
   - Every move must fit inside remaining − emergency/2.
   - 15 s emergency reserve: below it, quick fallback moves without search.
8. **Telemetry:** one JSON line per move: wall, belief size and time, phases,
   evaluations, RSS, coverage.

Information available during play: only our own observations, own moves and
the clock. The opponent model input is a *hypothesised* opponent view rebuilt
from each candidate board's move path. The true board is used only offline:
labels, audits, replay analysis.

### 3.2 Key design choices and contributions

Unless stated otherwise, matches are 180+2, colour-paired and played one game
at a time, with 95% intervals in brackets. A 20-game match resolves only about
±150 Elo, so most single matches are suggestive rather than conclusive.

#### 3.2.1 A search that computes what the paper specifies

Misty v1.6 had Obscuro's skeleton, but several parts behaved differently from
the paper. It turned carry-over off. It built the re-solved region (KLUSS)
with an off-by-one depth and let nodes outside it receive solver updates. It
updated shared information sets on every root visit, so results depended on
root order. It omitted reach gifts, approximated Resolve and Maxmargin per
world with a hard switch, and renormalised removed probability at commit. A
native bug passed every leaf value to the solver as 0, and hand-written
guards could replace the solver's move.

We first wrote a slow, exact reference for each mechanism: subgame
construction, blueprint carry-over, gifts, both gadgets with the continuous
blend, and last-iterate purification. We then fixed the native code to match.
Solver passes now freeze both strategies, sum counterfactual advantages over
all histories of an information set and update once. Excluded nodes stay
untouched. Leaves use one Stockfish 14 depth-1 MultiPV call on the parent
position, scaled by tanh(cp/600). The committed move goes to the referee with
no veto, book or fallback.

Obscuro's guarantees and strength rest on these exact mechanisms; an
approximate gadget or update silently changes the objective. Everything else
in the bot builds on this core. The cost was speed: the first faithful
version searched only 1,369 nodes per move, which forced the systems work
below. Dropping Misty's guards also means relying entirely on search quality.
One of those guards, however, had replaced a zero-risk move with a certain
king loss in 11 reproduced positions.

As evidence, 153 tests check the references against an independent exact
solver on tiny games, and Misty's two failing tests pass in the corrected
build. The corrected solver pass alone scored 0.552 [0.498, 0.605] over 300
games against original Misty. The final bot beat original Misty 18.5/20
[82%, 100%], though that measures the whole bot at about 10× the thinking
time.

#### 3.2.2 Making paper-scale search fit in 2 sandboxed CPUs

Misty searched for 0.5 s over 32 roots on one thread, capped at 2,000
expansions. Our first faithful version reached 1,369 nodes per 5 s move,
against the paper's 1.07 million. We closed the gap in three stages.

1. **Python fixes** (31,849 nodes): floats in the hot path with exact
   arithmetic only at commit, a lean Stockfish client, GIL-free solver passes
   and child generation in Rust.
2. **Rust rewrite** (408,118 nodes): the whole tree, carry-over and commit
   moved to Rust, cutting commit from 30 s to 0.03 s.
3. **Arena-specific work:** nodes shrank from 2.1 KB to 0.5 KB under a
   1.5M-node cap, and expanders were fed between solver half-passes. For the
   gVisor sandbox, where pipes and clock reads are slow system calls, we
   batched Stockfish queries, ran Stockfish in-process (one library copy per
   engine, made at build time because the server's /tmp is noexec), and read
   time from the CPU counter.

More nodes means more hidden boards and replies are actually evaluated, and
the paper's results assume about a million. The paper's 1 solver + 2 expander
layout uses both CPUs, and node size decides how large the tree can grow
beside the belief and the model under 4 GiB. Stockfish takes 72–75% of
expander time, so threads cannot simply be added. A larger node cap only
helps if throughput fills it: in early matches every version ran at about
400k nodes.

Measured nodes per move:

| Setting | Nodes per move |
|---|---:|
| Unloaded Mac | 1.0–1.5M |
| gVisor container, 2 CPUs (mimicking the arena), before the sandbox fixes | 342k |
| Same container, after them | 834k |

Inside gVisor, the in-process build beat the previous build 9.5–3.5 over 13
games (about 766k vs 350k nodes). On the Mac, where both run at full speed,
the same pair was even (9–11).

#### 3.2.3 A belief that does not break

Misty's 500,000-board belief became approximate at its cap. Once the true
board fell out, a later observation could empty the belief entirely and force
a forfeit. This happened in 2 of 4 early games against Misty and in 3 of 300
Misty-versus-Misty games.

Our belief is exact up to 466,844 boards, a cap set by a 0.5 GiB budget at
about 1,150 bytes per board. Before a step that would overflow, the bot
estimates the growth and subsamples parents by weight, instead of running the
step and discarding it. If an observation contradicts every board, it tries an
exact replay from the last safe point (2 s) and then a sampled re-derivation
(2 s). As a last resort it repairs the kept boards: hidden pieces are moved or
swapped until each board matches the current view.

A consistent but approximate belief keeps the bot playing, while a forfeit
loses outright. Subsampling keeps the boards the opponent model weights
highest, and the search tree has to accept roots whose histories were edited.
The cost is that an approximate belief can miss the true board, which hurts
most in exactly the hidden-attacker positions where we lose. Capping the time
per step instead raised belief failures from 4 to 7 of 20 sides, so we
reverted it. On the 10 biggest-belief replays, repair cut mid-game breakdowns
from 4/20 sides to 0/20 and the slowest step from 60 s to 5 s. The final
version played 58 arena games without a forfeit, crash or time loss.

#### 3.2.4 A transformer opponent model that weights the belief

Obscuro treats every board consistent with our observations as equally
likely. Strong opponents do not play at random, so boards on which their
recent moves would have been sensible should count more.

Our model is a 19.7M-parameter transformer. It predicts a strong (≥ 1700)
player's next move from only that player's last 8 observations and moves. It
uses 64 square tokens, 10 layers of width 256, a learned position-dependent
attention bias (smolgen) and a from × to move head, with Black mirrored to
White. Because its input is the mover's own view, we can rebuild that view for
every hypothetical board. Each board is weighted by the model's probability of
the move the opponent actually made. We trained it on 13.7M decisions from
210,850 arena games, in three warm-restarted runs of about 9 hours on a Mac
mini. It ships as a 24 MB int8 ONNX file.

Another team measured +120 to +300 Elo from a better belief, against +22 Elo
from doubling think time. Our largest loss bucket pointed the same way: 82 of
171 v5 losses lost a piece to an unseen attacker. The model never runs inside
the search; it changes belief weights, which change which boards are searched
and how much each counts (3.2.5).

Its cost is about 5.7 ms per board, or about 290 s for a 51k-board belief. So
only the 256 heaviest boards per opponent move are scored, and that work
runs in the opponent's time where possible (3.2.6). Scoring in batches of 32
instead of 256 saved about 0.5 GB at equal speed.

Offline, the model is strong:
- **Log-loss:** 1.762 nats against 3.351 for uniform, so the played move gets
  about 5.7× more probability. Top-1 accuracy is 46.1% and top-5 is 81.6%.
- **Generalisation:** on 83 games played after the data snapshot it scores
  1.741 nats with no drift.
- **Calibration:** expected calibration error 0.012 without temperature
  scaling.
- **History:** with 1, 2, 4 or 8 views of history, log-loss is 2.58, 2.17,
  1.94 and 1.74 nats.

On replays, the true board was among the searched boards 87% of the time
against 36% with uniform sampling. On 38 replayed losses that captured into a
hidden defender, the weighted bot repeated the capture 12 times against 23.
More think time alone did not help (24/38 at 10 s). In games, however, big_v3
against big_v2 was 17.5/40 (−44 Elo, [−161, +64]). Better offline loss did not
produce a measurable gain in play.

#### 3.2.5 Turning belief weights into search: weighted roots and the KL gadget

Obscuro samples roots uniformly, and its gadgets give every root equal reach,
so belief probabilities never reach the solve. Our first model test changed
nothing for that reason: plain carry-over never read the weights. We tried
three designs:

1. **Fresh roots with a KL gadget,** adopted from another team. Each move draws
   64 roots by weight and 64 uniformly. The gadget charges the opponent 0.15
   per nat of divergence from the belief prior.
2. **Carry-weighted roots.** These kept tree reuse and drew half the top-up
   roots by weight. They had no effect on 54% of moves (beliefs of at most 256
   boards) or on another 33% (no top-up needed).
3. **Final design: carry-weighted roots plus the KL gadget.** Each root group's
   prior is the summed model weight of its boards, and tree reuse and the
   256-root target are kept.

KL is the only one of these gadgets that uses belief probabilities. In the
other team's roughly 2,000-game ablations, removing it cost 115 Elo and
returning to inherited roots cost 87. The KL gadget replaces the paper's root
gadget, which makes it one of our deliberate departures from Obscuro. It gives
up the exploitability guarantee relative to the blueprint in exchange for
using the belief, and fresh sampling also gave up about 21% of nodes. Fresh +
KL + model drew the previous bot 10.5–9.5 (≈ +17 Elo, [−92, +130]) despite
searching fewer nodes. The first arena version with the final design scored
59.2% over 92 games, against 51.2% over 374 for its predecessor, though other
changes and the opponent pool confound that comparison.

#### 3.2.6 Belief work off our clock

With the model, belief steps scored boards on our own clock. At the cap, an
overflowing step ran in full, was discarded and was redone on a subsample. On
the replay of one long arena game, belief work on our clock totalled 53.2 s.

We made three changes:
1. **Estimate before stepping:** the bot now estimates growth and subsamples
   before the step, and scores each query once per move.
2. **Prefetch:** right after we move, a background thread applies our move to
   every board in place and scores the opponent's 512 heaviest next queries
   while they think.
3. **Filter instead of recompute:** the opponent's reply then only filters the
   precomputed successors by the new view.

The opponent's thinking time is free, while every second on our clock comes
out of search. The cost is more code paths that must agree exactly (tests
check that they do), and no saving when the opponent replies instantly. On the
replay, on-clock belief work fell from 53.2 s to 25.6 s, then to 20.9 s, then
to 11.2 s with the history tree (3.2.7). The prefetch covered 91% of the next
step's queries and returned about 0.7 s per move to search.

#### 3.2.7 Belief storage as a shared history tree

Each belief board used to carry its full move list. An append-only table of
position strings for the repetition rules never shrank: by ply 75 of the
replay it held 3.7M entries (about 2 GB) for a belief of only 82k boards.

Now a board is a pointer into a shared tree of histories plus a weight. Each
node stores one position and is freed with the last board through it.
Repetitions, past opponent decisions and events are read along the path. One
ply back, 82k boards collapse to about 20k histories, so the tree costs about
1.2 nodes per board. This made filter-instead-of-recompute affordable and left
more memory for the search tree. Every lookup by history had to move onto
path walks. One of those walks scanned thousands of repetition sets in a
shuffling endgame and produced a 25 s move, fixed with a binary search.

On the replay, belief memory stayed flat at about 520 MB instead of growing
to 2.1 GB, and step time fell from 0.4–0.5 s to 0.2 s. In play, median belief
time at 100k or more boards fell from 1.90 s to 0.21 s, and the worst case
from 7.4 s to 1.5 s. The build beat the previous upload 14–6 (+147 Elo,
[−12, +416]). Peak memory per game did not drop, because the search tree,
not the belief, dominates most games.

#### 3.2.8 Time management for a 180+2 clock on a slow sandbox

The search had a fixed budget, but the setup before it was unbounded. In one
match 6 of 854 moves took 10–25 s. All of them were spent carrying the old
tree into the new turn, at about 150 µs for each of 58k–169k retained
histories.

The budget is now min(cap, clock/20 + 0.8 × increment), minus belief time and
a learned overrun. Every move must finish half of a 15 s emergency reserve
before the clock runs out; below the reserve the bot plays without search.
Belief recovery gets at most a third of the move's ceiling. The setup carries
at most 5,000 retained histories, keeping whole root groups with the most
opponent reach. The cap moved from 5 s to 7 s, because local games ended with
about 67 s unused, and then back to 5.5 s. Arena moves run slower (10–18 s at
small beliefs), and long arena games had already ended with 16–26 s left at
5 s. An adaptive plan that spends more on critical moves was built but left
off.

A time loss forfeits the game, and unbounded setups steal search from the
moves that need it most. A higher cap searches more but leaves less margin on
the slower arena machine, and the carry cap discards some reusable search.

With the carry cap and lookup fix, the longest move in a 20-game match was
7.1 s (previously 25.4 s). Stockfish evaluations at large beliefs rose from
about 6k to about 21k per move, and that build beat the previous upload
13.5/20 (+127 Elo, [49.5%, 85.5%]). Neither 7 s against 5 s (11/20) nor the
adaptive plan (11/20, [−89, +170] Elo) was significant. The final version had
no time losses in 58 arena games, with a lowest end-of-game clock of 11.6 s.

#### 3.2.9 Considered and not adopted

We did not adopt four ideas:
- **"Don't hang the piece" veto:** it would target our main loss pattern
  (§5.4), but it breaks the paper's no-veto commit and was never tested in
  games.
- **Watchdog that kills slow moves:** we bounded the work instead.
- **Deeper Stockfish leaves:** the paper uses depth 1.
- **One model call per distinct opponent view:** on a real game, 51,154 boards
  produced 51,154 distinct views, because boards differ in exactly where the
  opponent's own pieces stand.

### 3.3 Training, data, and compute

The final bot plays with no learned policy. Its only trained component is the
opponent model, which weights the belief. All training data came from the
course arena's public replay API; none came from self-play. Development ran on
two Apple Silicon Macs (a 10-core MacBook and a 24 GB Mac mini), plus a gVisor
Docker container with 2 CPUs and 4 GB that mimics the arena. Local evaluation
matches were played one game at a time at 180+2, about 3.5 hours per 20 games.
In competition the bot has 2 CPUs, about 4 GiB and the 180+2 clock. Per move it
searches for at most 5.5 s, which is about 1M tree nodes and 25–30k Stockfish
leaf evaluations. Its belief holds at most 466,844 boards, and peak memory is
about 2.6 GB per game.

#### 3.3.1 End-to-end learned policies (abandoned)

Our first approach learned the policy directly. The supervised corpus was
61,445 arena replays (September 19 to October 25), filtered to teams rated
1800 or more. That gave 61,391 usable games and 5.95M move labels from 15 teams
and 138 team versions, split 55,250 / 6,141 games for training and validation.
Two teams contributed 46% of appearances, which later mattered. We swept
feedforward against recurrent CNNs, optimisers, learning-rate schedules,
normalisation and residual depth. The full-data runs, on the MIT ORCD cluster,
ranged from an 851k-parameter residual network to a 2.15M-parameter plain CNN.
Held-out top-1 accuracy rose from 31.15% to 34.88% with a 1,819-plane history
encoding, and to 36.45% with a wide joint move-and-outcome model.

We then trained these networks with PPO on an NVIDIA L40S, with 16-core CPU
jobs generating games. The PPO actors scored 69–79% against their supervised
starting points, but the critic never learned useful values: its outcome
predictions correlated 0.90 with the previous batch of games and 0.14 with the
current one. The longest run (wide network, Adam, 5,400 updates over about
86,400 games) raised its score against the frozen incumbent from 53.5% to
78.5%. Against a broader population, however, it scored only 50.79%, and 57% of
its late wins as Black were the same 7-ply trap. PSRO did not fix this: 10
rounds of 500 updates, a 23-policy population, 80,000 training games and
26,430 payoff and selection games produced no new champion (56.84% against
59.55% for an older wide policy on a common 19-opponent set).

We stopped when our best learned policies met a search bot. Against Misty they
lost 1–22–1 and 0–22–2. In 39 of 45 losses a surviving move existed, but the
policy could not see the hidden attacker. Our diagnosis had four parts. The
training and evaluation opponents rewarded narrow specialisation. The critic
chased noise. The network modelled hidden state only implicitly. And the
reward (win, loss, small draw bonus) did not match the leaderboard score.
Learned corrections to Misty's search were no more successful. We tried learned
world weights, leaf blends, root tie-breaks, a reranker and an online PPO
controller (stopped at update 354 of 1000, after 22,656 games). None survived a
confirmation match, so all later work kept search with frozen Stockfish leaves.
[verify: total cluster GPU/CPU hours]

#### 3.3.2 The opponent model

The opponent model was the one learned component worth keeping, because it
does a narrower job: predicting moves, not choosing them. Its data are 210,850
arena games in which at least one side was rated 1700 or more, taken from the
leaderboard snapshot of December 8. From these we kept only moves by players
rated 1700 or more: about 13.7M decisions, split 98/1/1 by game (128,559 test
decisions). We re-simulated every replay through the course referee to rebuild
each mover's own observations, and none was rejected. Following our standing
rule, the processed arrays are cached so that later runs load them directly.

**Architecture.** The model is an encoder-only transformer [Vaswani et al.,
2017] over 64 tokens, one per square. Each token sums three things:
- one learned embedding per history slot of what the mover saw on that square
  in each of its last 8 views (15 symbols: 12 pieces, empty, unseen, padding);
- a projection of 16 flags marking the origins and destinations of the
  mover's last 7 moves and whether the square is a legal origin or
  destination now;
- a learned square embedding.

Folding time into the token instead of using 512 time × square tokens makes
attention 64× cheaper, which matters because the model runs on hundreds of
hypothetical boards per opponent move on 2 CPUs. The trunk has 10 pre-norm
blocks [Xiong et al., 2020] with width 256, 8 heads, a GELU MLP of width 1,024
[Hendrycks & Gimpel, 2016], no biases and no dropout.

Each attention layer adds a position-dependent bias to its scores. This is
smolgen, from Leela Chess Zero's transformer networks [Monroe & Chalmers,
2024]. Each square is compressed to 32 features, a dense layer turns them into
a 256-dimensional board summary, and each head maps that summary through a
64×64 template dictionary, shared by all layers and initialised to zero, to
get its own 64×64 bias. Leela reports that smolgen gains more strength than
extra depth. In our model it learned rank-and-file, diagonal and knight-jump
heads by itself. It accounts for 59% of the parameters but only about 16% of
the FLOPs.

The output is a bilinear from × to head, the same factorisation Leela uses for
its policy: each square gets a "from" query and a "to" key, and their dot
products give 4,096 move logits. A softmax over the mover's legal moves only
gives the conditional probability π(move | board) that the belief needs. This
head costs 131k parameters, where a flat head would need 67M. At inference a
2% uniform floor ensures one surprising move cannot zero out the true board.
In total the model has 19,706,880 parameters and needs about 1.27 GFLOP per
forward pass.

**Optimisation.** The loss is cross-entropy of the played move over legal
moves. That is exactly the quantity the belief multiplies by, so the training
objective and the use coincide. The optimisers are:
- Muon (orthogonalised momentum) [Jordan et al., 2024] for the 2-D weight
  matrices of the blocks and the move head, with the RMS-matching scale of Liu
  et al. [2025] so that one schedule drives both optimisers;
- AdamW [Loshchilov & Hutter, 2019] for embeddings, norms, the flag projection
  and smolgen's shared map, with weight decay 0.01.

Training used 500 warmup steps, cosine decay, gradient clipping at 1, batch
256 and bf16 on the Mac mini's GPU. fp16 overflowed to NaN about an hour into
the first run, most likely in the pre-norm residual stream or the uncapped
smolgen bias; we switched to bf16 and scaled the move-head query before the
dot product. A temperature fitted on validation afterwards came out at
1.006–1.033, so the raw model was already calibrated.

The 19.7M-parameter transformer (§3.2.4) trains with Muon on its 2-D weight
matrices and AdamW on the rest. We used a cosine schedule, batch 256, two
passes over the data per run, and bf16 on the Mac mini's GPU. fp16 overflowed
to NaN, which we traced to the move head and fixed by scaling its query. We
chose the learning rates from three 10-minute sweeps on the MacBook, then
trained in three warm-restarted runs of about 9 hours each, halving the
learning rate each time. Test log-loss went from 1.915 nats (top-1 42.7%) to
1.800 (45.3%) and finally 1.762 (46.1%, top-5 81.6%), against 3.351 for a
uniform choice over legal moves. Training loss for the last run was 1.69,
slightly below validation, which suggests memorisation was beginning and more
data, not more passes, is the next lever. On 83 games played after the data
snapshot, the final model scored 1.741 nats, so it had not drifted.

For deployment we export the model to ONNX and quantise it to int8 (24 MB). This
costs 0.004 nats and keeps 94.9% top-move agreement with the full-precision
model. It runs on CPU in batches of 32 at about 1 s per 256 boards, mostly
during the opponent's turn. Total training compute was about 27 hours on one
Mac mini, small next to the end-to-end phase.

| Run | Init | LR (Muon / AdamW) | Wall time | Test NLL | Top-1 | Top-5 |
|---|---|---|---:|---:|---:|---:|
| big_v1 | scratch | 0.01 / 1.5e-4 | 9.1 h | 1.915 | 42.7% | 77.6% |
| big_v2 | big_v1 | 0.005 / 7.5e-5 | 9.0 h | 1.800 | 45.3% | 80.7% |
| big_v3 | big_v2 | 0.0025 / 3.75e-5 | 8.9 h | 1.762 | 46.1% | 81.6% |

---

## 4 Development and Competition Submissions

### 4.1 Narrative timeline (phases)

**Phase 0 (Oct 25–27): tooling.**
- Replay viewer, game downloader.
- First supervised move predictors: CNN and recurrent CNN.
- Local evaluator against the course baseline: the original neural policy
  beat the baseline 19–1.
- Lesson: argmax sampling caused 20/20 threefold-repetition draws, which led
  to stochastic sampling at T = 0.9 (EXPERIMENT_HISTORY §1–2).

**Phase 1 (Oct 27 – Nov 4): supervised imitation** (EXPERIMENT_HISTORY §3–29).
- Sweeps: feedforward vs recurrent, activation, size, Adam vs AdamW, LR,
  warmup/cosine, He init, BatchNorm, dropout, residual depth, reduced head.
- Full-data cluster runs:
  - Full plain CNN 64/256 with conv-BN, 2.15M parameters.
  - Medium residual 32/128 with 3 blocks, 851k parameters.
  - Small residual.
- Findings:
  - Recurrence alone did not help.
  - Best clip5/BN full CNN beat the small residual 68–32.
  - Medium residual vs full CNN: 100 games (EXPERIMENT_HISTORY §29) **[verify
    score]**.
  - The "boosted" 1,819-plane history encoding raised held-out top-1 from
    31.15% to 34.88%. The wide joint move+outcome model reached 36.45%.

**Phase 2 (Nov 4–12): end-to-end RL** (RL_EXPERIMENT_HISTORY §30–80).
- Paired PPO of the full CNN and the residual, 2,200 updates. The RL actors
  scored 69–79% against their supervised starts.
- Critic never became good: fresh outcome EV ~0.02.
- Value warmup, independent critic fits (overfit), lambda = 1.
- Boosted and outcome-pretrained PPO.
- Wide Adam PPO 400 → 5,400 updates on 80k games:
  - The frozen-incumbent score rose 53.5 → 78.5%, but across the broader
    population it was only 50.79%.
  - It learned narrow exploits: 57% of its late black wins were exactly
    7-ply.
- **PSRO**: 10 rounds × 500 updates, 23-policy population, 25,300 matrix games.
  Common-19-opponent scores:

  | Policy | Score |
  |---|---:|
  | best320 (old wide Adam) | 59.55% |
  | PSRO latest5000 | 56.84% |
  | Fixed-opponent latest5400 | 50.79% |
  | Supervised | 46.61% |

  No new champion.
- Diagnosis (§80):
  - Training and measurement distributions reward specialisation.
  - The critic chases small-batch outcomes (fresh prediction means correlate
    0.90 with the *previous* rollout and 0.14 with the current one).
  - The representation only implicitly models hidden state.
  - The reward was win/−1/draw+0.1 with γ 0.99, not the leaderboard score.
- **Why we stopped (key negative result):** against **Misty**, best320 lost
  1–22–1 and PSRO best3900 lost 0–22–2 (RL §116–117, 93.8–97.9% for Misty).
  In 39 of 45 losses, the learned policies had a surviving move available but
  could not see the hidden attacker (RL §119).
- Arena transfer audit: 6 of the 8 top arena versions were absent from our
  training corpus (§113).

**Phase 2b (Nov 11–Dec 3): learning on top of search** (RL §84–147,
`docs/OBSCURO_MISTY_EXPERIMENT_LOG.md`).
- Experiments:
  - King-risk adjustments.
  - Two-ply search with learned leaves.
  - Learned world weights: 50% vs Misty.
  - Learned leaf blend inside Misty: 28%.
  - Learned root tiebreak: 37.5%.
  - Misty all-action teacher, reranker (failed held-out confirmation, §142).
  - Online PPO controller over native Misty (stopped at update 354).
  - Misty search-time campaign: 3 s scored 62.5% in discovery but 45.8% in
    confirmation.
  - Misty tuning up to 30 s / depth 4: 998 games, no confirmed winner.
- Lesson: learned corrections to a strong search were hard to validate and
  mostly did not transfer. Frozen Stockfish leaves stayed best.
- Misty also beat the public JS Obscuro 15–1 (§125).

**Phase 3 (Dec 3–5): Obscuro parity** (two-person split; Section
"Individual Contributions").
- Two people in parallel: Jesus on the game-theory side (what subgame is
  solved, carry-over between turns, gadgets, commit), Akshat on the solver and
  systems side (solver passes, pruning, tree growth, threads, belief speed).
- Steps in order (see "Obscuro parity work, spelled out" at the end of §2):
  0. Audit Misty against the paper.
  1. Independent exact solver for tiny games.
  2. Reference construction of the re-solved subgame.
  3. Carrying the search across turns.
  4. Gifts and the Resolve gadget.
  5. Maxmargin and the gadget switch.
  6. Purification and commit.
  7. Fix the native engine and wire it into real chess.
- 153 tests for the exact reference implementations; Misty's own 2 failing
  tests preserved, then fixed in the corrected build.
- Akshat's side: solver verification, scoped solving and pruning, tree growth
  and a faster Stockfish client, 1 solver + 2 expander threads, stable node ids,
  a 3.4× faster native belief, and the match runner.
- Checkpoint result: improved Misty vs original Misty, 300 games, 0.552
  [0.498, 0.605].

**Phase 4 (Dec 4–7): making it fast** (`OPTIMIZATIONS.md`): 1,369 → 1.0–1.5M
nodes; packaging; uploads v1–v8 (table below).

**Phase 5 (Dec 7–10): belief quality.**
- Fresh roots + KL gadget.
- Opponent-model dataset, transformer, ONNX, three big runs.
- Carry-weighted roots + KL prior.
- Prefetch.
- Belief cap by weight.
- Loss forensics (`losses.py`, `why.py`, `recap.py`).

**Phase 6 (Dec 10–11): systems again.**
- No wasted step at the cap.
- In-place prefetch, filter-for-own-move.
- Belief history tree.
- Carry cap, index_of fix.
- Time cap tuning.
- big_v3.

### 4.2 Submission table (fill Table 1 from this)

Arena records from the API (`/api/games?player=<our id>`, 2026-12-11).
Arena version numbers differ from our local build numbers.

| Arena ver. | First game (UTC) | Local build / commit | Main change | Arena record | Score |
|---|---|---|---|---|---:|
| v1 | Dec 5 14:42 | `obscuro.zip`, de79aa3 | First packaged Obscuro: tournament driver, offline build, native belief + Rust tree | 5–5–0 | 50.0% |
| v2 | Dec 5 16:49 | obscuro-v2, ab66950 | Per-move telemetry, bounded belief-step time, queue cap 256 | 7–5–0 | 58.3% |
| v3 | Dec 5 19:08 | obscuro-v3 (2132790) or v4 (623c71c) **[verify]** | 0.7 KB nodes, 800k cap, belief rescue (v4: 0.5 KB nodes, 1.5M cap) | 58–47–3 | 55.1% |
| v5 | Dec 6 19:18 | obscuro-v7, e58c93f | In-process Stockfish, CPU-counter clock, RSS limits (gVisor 410k → 834k nodes) | 187–178–9 (374 games) | 51.2% |
| v6 | Dec 7 03:32 | **[verify]** likely local v8 (619fdc3, in-process SF loader fix for the noexec /tmp) | — | 30–34–0 | 46.9% |
| v7 | Dec 10 05:02 | obscuro-v9 | Opponent model big_v2 + carry-weighted roots + KL gadget; old belief code | 54–37–1 | 59.2% |
| v8 | Dec 10 22:57 | obscuro-v11 (dda7bbb), uploaded before the index_of fix | Belief tree, prefetch fixes, filter, carry cap | 4–4–0 | 50.0% |
| v9 (final) | Dec 11 01:19 | obscuro-v15, 15d2e0a | + index_of fix, 5.5 s cap, big_v3 | 35–22–1 | 61.2% |

- Totals: 380–332–14 over 726 rated games.
- Rating at the snapshot: 1729.7, rank 27 of 65. Top of the leaderboard:
  Greek Gift 2157, Next 2095, Magnus RLsen 2093.
- **Note:** v5 games continue until Dec 10, which suggests v6 was reverted to
  v5 **[verify]**.
- No learned-policy or Misty bot was ever uploaded. All 726 games are
  Obscuro-based. Say so in the report: the RL work was evaluated only locally.

Local builds that were not uploaded:
- v10: tree belief (14/20 vs v7).
- v12: + 7 s cap (13.5/20 vs v7).
- v13: v12 + big_v3.
- v14: 5.5 s + big_v2.

---

## 5 Evaluation and Results

### 5.1 Evaluation protocol

- **Local referee:** `referee.py` is the canonical course rules, 180+2, 1,000
  plies. Bots run as separate processes and see only their views.
- **Match tool:** `python -m experiments.obscuro.match`:
  - Colour-paired games (each seed played with both colours).
  - `--seed` fixed per experiment; follow-ups use new seeds.
  - `--workers 1`: one game at a time.
  - Reports score, 95% interval (pair bootstrap) and failures.
  - Standing rule in AGENTS.md: tournament conditions only; shorter budgets
    count as smoke tests.
- **Hardware caveat:** macOS cannot pin CPUs, so local games are not 2-CPU
  pinned. The gVisor container is used for throughput benchmarks, not
  strength.
- **Arena vs local:**
  - The arena is slower per move (10–18 s moves at small beliefs that take ~5 s
    locally).
  - The arena has different opponents and an Elo update.
  - Local tests compare versions head to head.
- **Separation of tuning and evaluation:**
  - The opponent-model test set is split by game.
  - An out-of-time set (83 games played after the training snapshot) was used
    only for evaluation.
  - For bot versions, each comparison used a new output directory and seed.
- **Earlier phases:**
  - Frozen-incumbent benchmarks, 5-seed round robins, PSRO payoff matrices.
  - Common-opponent recount to remove selection bias (RL §80).
- **Offline forensics:**
  - `why.py`: classifies each loss by material swing, attacker visibility and
    how the king fell.
  - `recap.py`: rebuilds our belief at a losing decision. Reports whether the
    true board is in the belief and the share of belief boards where the
    recapture is possible. Re-runs the search and Stockfish depth 14 on the
    true board.

### 5.2 Competition performance

- Final version (arena v9 = local v15): **35 W / 1 D / 22 L = 61.2%** in 58
  games. All games ended by king capture; no time losses. Lowest clock left:
  11.6 s.
- Team overall: 726 games, 380–14–332. Rating rose from ~1705 to 1730 after
  v9.
- Earlier versions (table 4.2):
  - v5, the longest-running, scored 51.2% over 374 games.
  - v7, the first with the opponent model, scored 59.2%.
- Per-opponent notes:
  - v8 (v11): 2/6 against 1626–1762 teams. v5 had 12.5/28 against those same
    three teams.
  - v9 beat 2jesters1king (1894) once.
- Official vs local: official = arena record and rating. Everything in 5.3 is
  local.

### 5.3 Ablations and component analysis (all local, 180+2, colour-paired)

| Comparison | Games | Score (A) | 95% interval | Source |
|---|---:|---:|---|---|
| Misty v1.6 vs best320 (learned) | 24 | 93.75% | [83.3, 100] | RL §116 |
| Misty hybrid vs best320 / vs PSRO best3900 | 24 / 24 | 97.9% / 95.8% | — | RL §117 |
| Misty vs public JS Obscuro (0.5 s) | 16 | 15–1 for Misty | JS 6.25% [0, 18.75] | RL §125 |
| New v1.6 + cf_pruned vs old Misty | 300 | 0.552 | [0.498, 0.605] | akshat_results |
| Obscuro v1 vs v2 / v3 vs v2 / v4 vs v3 | 20 each | 13.5–6.5 / 12–8 / 12–8 | — | memory: speed plan; OPTIMIZATIONS §"Strength result" |
| v7 (in-process SF) vs v4 | 20 | 9–11 | — | OBSCURO_SUBMISSION / memory |
| big_v1 vs deployed (invalid: carry roots ignore weights) | 20 | 12–8 | — | OPPONENT_MODEL_TRAINING |
| Fresh + KL + big_v1 vs deployed | 20 | 10.5–9.5, ≈ +17 Elo | [−92, +130] Elo | report §7.2 |
| Model version (big_v2) vs deployed | **[verify]** | — | — | `./mm` runs |
| Adaptive vs fixed time plan | 20 | 11/20, +35 Elo | [−89, +170] Elo | 2026-12-10 A/B |
| Belief-tree build (v10) vs v7 (arena v5) | 20 | 14–6, +147 Elo | [−12, +416] Elo | BELIEF_TREE_PLAN |
| v12 (carry cap + fix + 7 s) vs v7 | 20 | 13.5/20, +127 Elo | [49.5, 85.5]% | `out/experiments/v12-vs-v7-20261210` |
| 7 s vs 5 s cap (Mac mini) | 20 | 11/20, ≈ +35 Elo | ≈ ±125 Elo | user's Mac mini run |
| big_v3 vs big_v2 (v12 code, 7 s, seed 1) | 20 | 6.5/20, −127 Elo | [−308, +3] Elo | `big-v3-vs-big-v2-v12-20261211` |
| big_v3 vs big_v2 (v15 vs v14 packages, 5.5 s, seed 2) | 20 | 11/20 | [24, 86]% | `v15-vs-v14-20261211` |
| … combined | 40 | 17.5/40, −44 Elo | [−161, +64] Elo | — |

Component evidence below the game level, which is often stronger than the
20-game matches:
- **Opponent model:**
  - NLL 3.48 → 1.74 nats on the fresh set (5.7× likelihood), ECE 0.012.
  - The true board was in the 128-root sample 87% vs 36% (uniform).
  - Its weight averaged a 10.5× median lift.
  - The losing capture was repeated 12/38 vs 23/38; with more think time (10 s)
    it was still 24/38, so this is a belief problem, not a depth problem.
- **Systems:** node counts per stage (3.2-B); belief time and RSS (3.2-C).
- **History window ablation** (test time): window 1/2/4/8 gives NLL
  2.58/2.17/1.94/1.74.

Confounders to state:
- 20-game matches resolve only ~±150 Elo.
- Several builds changed more than one thing (v12 = cap + fix + 7 s).
- Local opponents are earlier versions of our own bot.
- Machine load varied between runs (the v6 vs v5 match ran under heavy load).
- The arena population changes over time; ratings are a single snapshot.
- Say clearly which components are *not* shown to help in play: big_v3 vs
  big_v2, the adaptive time plan, the 7 s cap.

### 5.4 Qualitative analysis and failure cases

**Final-version losses** (arena v9, 22 losses; `why.py`; games in
`out/arena_version9_losses`):

| Category | Losses |
|---|---:|
| Piece lost to an unseen attacker | 18 |
| King lost to an unseen attacker | 2 |
| Slow bleed | 1 |
| Early king hole (18-ply game) | 1 |

- In 16 of the 18, the piece was taken right after we moved it there.
- Pieces lost: queen ×7, rook ×5, minor piece ×4, plus 2 unseen promotions.
- How the king fell: walked into an unseen attack 11, check not seen 8, check
  seen but no escape 3.
- Median ply 66, median clock 58 s at the swing: time is not the cause.

**`recap.py --check` on the 8 biggest swings:**
- The played move cost 540–5,430 cp vs Stockfish's best on the true board.
- The share of model-weighted belief boards where the recapture was possible:
  2.9%–94%.
- **Example ho0txe0y:** 94% of belief boards allowed the pawn recapture, and we
  still played Qa3–b3. Replaying the search: the averaged tree value of that
  move was +0.40 while it was −0.86 on the true board.
- Re-searching 4 of these positions on the Mac at 5.5 s picked a safe move
  each time. The bot always plays the top action, so the arena blunders come
  from search instability or the lower compute there, not from sampling.

**Earlier pattern, v5 losses** (171 losses):
- 82 were pieces lost to unseen attackers; 38 were captures into a hidden
  defender. This motivated the opponent model.
- First upload: 0–4 against 1,760–1,860-rated teams, all by walking into
  unseen attackers.

**Systems failures seen and fixed:**
- Belief collapse to empty → forfeit: 3 of the 300 games of the improved-vs-original Misty match. Fixed with sampling
  at the cap, then repair.
- 10–25 s moves from turn setup (6 of 854 moves).
- A 25.4 s move from `index_of` in a shuffling endgame (clock 29 s → 6 s).
- Memory growth to 2.1 GB from the append-only position table.

**Strengths to show:**
- Wins against 2jesters1king (1894).
- Clean sweeps of mid-ranked teams.
- No time losses across 58 final games despite the slow sandbox.
- Pick one won game and one lost game to walk through with board diagrams
  (replays in `out/arena_version9`).

---

## 6 Discussion and Limitations

**Most valuable:**
1. Switching from learned policies to belief-state search.
2. Systems work that made the paper-scale search fit in 2 sandboxed CPUs.
3. The opponent model, judged by belief-level evidence.
4. Forensics tooling (`why.py`, `recap.py`) that turned arena losses into
   testable hypotheses.

**Did not work or not shown:**
- End-to-end RL / PSRO: specialisation, weak critic, objective mismatch, no
  explicit belief.
- Learned corrections inside Misty.
- More think time in Misty: 62.5% → 45.8%.
- The adaptive time plan.
- big_v3 over big_v2 in play.
- The 7 s cap.
- Time-capped belief steps: tried and reverted, because they raised belief
  failures from 4 to 7 of 20 sides.
- The idea that many belief states share one opponent view: 51,154 states had
  51,154 distinct views.

**Remaining weakness:**
- Moving high-value pieces onto squares a hidden piece defends.
- The belief often "knows" the risk, but the search value averaged over sampled
  roots does not reflect it.
- Candidate fixes (not built):
  - A belief-weighted hanging-piece check before commit. This departs from
    the paper's no-veto rule.
  - Deeper leaves (SF depth 2–3).
  - A king-safety term from attacked squares in the belief.

**Evaluation limits:**
- Small local samples.
- Self-play-ish opponents.
- macOS without CPU pinning.
- Arena hardware is slower than local.
- The arena ratings snapshot and opponent mix drift.
- No 60+ game confirmations, because of the deadline.

**Paper parity limits** (be explicit):
- A finite development tree, not certified full parity.
- Exactness flag: "explicit-state-support-completeness-not-established".
- Belief cap and sampling: the paper uses an uncapped exact belief.
- The KL gadget and fresh/carry-weighted roots replace the paper's
  Resolve/Maxmargin in the final bot.
- Reference correctness ≠ native parity ≠ playing strength (AGENTS.md).

**With more time:**
- More opponent-model data (games after Dec 8).
- Opponent identification / per-team experts (per-team NLL ranges 1.46–1.98).
- A distilled small model for all belief states.
- Window 16.
- A proper in-place re-root of the search tree.
- ≥ 60-game confirmations.
- The safety check above.

---

## 7 Conclusion (draft points)

- We built an Obscuro-style FoW bot by auditing and correcting Misty against
  the paper, then made it run at near-paper scale inside a 2-CPU gVisor
  sandbox, then weighted its belief with a transformer opponent model.
- Evidence:
  - The final version scored 61% over 58 rated arena games, our best version.
  - +147 / +127 Elo point estimates vs our previous upload, both 20-game local
    matches.
  - Strong belief-level gains from the model.
- Main lesson: in imperfect-information chess, what the bot believes and how
  fast it can search that belief mattered more than any amount of end-to-end
  policy learning we tried.

---

## AI Use Statement (facts to include; follow the ICLR 2027 policy)

- **Method implementation:** large parts of the code were written with AI
  coding assistants under our direction:
  - Claude Code: 30 commits authored "Claude" (e.g. the perf fixes and the
    Rust tree port, Dec 5), plus most Dec 7–11 work done in Claude sessions
    and committed under Jesus's name.
  - Akshat's branch names (`codex/akshat/...`) indicate OpenAI Codex
    **[verify with Akshat]**.
- **Experimental design / methodology:** the AI proposed and ran experiments,
  match protocols and analyses (loss forensics, belief checks). We chose which
  to run, set the standing rules (tournament conditions, dataset caching) and
  made the upload decisions.
- **Data cleaning:** replay validation and re-simulation scripts were
  AI-written; every replay is checked against the referee.
- **Qualitative analysis and interpretation:** AI-drafted analyses of losses
  and result docs (e.g. `docs/*`, this outline). The report text must be
  checked and rewritten by us.
- **Writing:** documentation and parts of this report draft.
- **How we checked AI work:**
  - Test suites: 153 tests for the exact reference implementations (tiny-game solver, subgame construction, carry-over, gadgets, commit); upstream suite failures
    preserved, not regenerated; Rust and Python tests for each belief and
    search change.
  - An independent tiny-game oracle for solver semantics.
  - Lockstep cross-checks between Python and Rust implementations.
  - Every engine change measured in full 180+2 games.
  - Packages verified file by file before upload.
  - Claims marked inconclusive when intervals cross zero.

## Individual Contributions (draft; confirm with Akshat)

- **Jesus Caraballo:**
  - Project setup and tooling: replay viewer, downloader, evaluator.
  - Supervised and RL/PSRO campaigns.
  - Misty campaigns.
  - Obscuro parity, game-theory side: the audit of Misty against the paper;
    the exact tiny-game solver; reference implementations of the re-solved
    subgame, carry-over between turns, gifts and the Resolve/Maxmargin gadgets,
    and purification/commit; the native solver fixes and the chess
    integration.
  - Performance work and Rust tree, arena packaging and all uploads,
    gVisor replication.
  - Opponent model (data, architecture, training, ONNX, integration).
  - Belief-tree rewrite, time management.
  - Loss forensics, evaluation.
- **Akshat (`iusethings`, 20 commits Dec 3–4):** Obscuro parity, solver and
  systems side:
  - Pinned baseline build, replay benchmark and parity matrix.
  - Solver verification: full-width PCFR+ reference with Nash gap, the
    counterfactual-weighted solver pass, exact-belief status, a referee-based
    mechanics oracle, seeded root sampling.
  - Scoped solving: counters for nodes inside/outside the re-solved subgame,
    zero-reach partial pruning.
  - Tree growth: expansion-starvation tests, evaluator semantics, a lean
    Stockfish UCI client (3.2× per query).
  - Parallel search: 1 solver + 2 expander threads, GIL-free solver pass.
  - Storage: stable node ids and remapping across turns.
  - Native exact belief (3.4× faster advance, made the default) and
    telemetry.
  - Colour-paired match runner and the 300-game improved-vs-original Misty
    result.
- **Joint:** the parity plan and its split into the two halves above (`jesus_improvements.md` /
  `akshat_improvements.md`), the shared contract (`docs/obscuro_contract.md`),
  and integration gates.

## References (to complete)

- Zhang, B. H., & Sandholm, T. Obscuro / superhuman FoW chess, arXiv v2
  (`docs/papers/README.md` has the version and checksum).
- Zhang & Sandholm 2021 (ZS21), subgame solving in DarkChess (Appendix D.1).
- Misty: github.com/brianhliou/misty @ 5ba2c31 (GPL-3.0-or-later).
- opowell/obscuro-chess @ 008841f (public JS Obscuro).
- Stockfish 14 + NNUE nn-3475407dc199.
- PPO; PSRO; PCFR+ / Regret Matching+; GT-CFR (Player of Games).
- Vaswani, A., et al. (2017). Attention is all you need. NeurIPS.
- Xiong, R., et al. (2020). On layer normalization in the Transformer
  architecture. ICML.
- Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs).
  arXiv:1606.08415.
- Monroe, D., & Chalmers, P. A. (2024). Mastering chess with a transformer
  model. arXiv:2409.12272 (Leela Chess Zero; smolgen and the bilinear policy
  head). [verify author list]
- Jordan, K., et al. (2024). Muon: an optimizer for hidden layers in neural
  networks. Blog post, kellerjordan.github.io/posts/muon.
- Liu, J., et al. (2025). Muon is scalable for LLM training. arXiv:2502.16982
  (RMS-matched update scale).
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization
  (AdamW). ICLR.
- Bertram, T., Fürnkranz, J., & Müller, M. (2022). Supervised and
  reinforcement learning from observations in Reconnaissance Blind Chess.
  IEEE CoG (inspired our wide CNN baseline). [verify venue]
- ONNX Runtime (int8 dynamic quantisation).
- The other team's "Search at the root" presentation (fresh roots, KL gadget,
  belief oracle numbers).
- Course arena and referee.

## Appendix A (suggested contents)

- `OPTIMIZATIONS.md` table of all performance changes, with benchmark
  definitions A/B/C.
- The opponent-model figures `docs/opponent_model_report/figures/fig01–fig13`:
  - Loss curves, LR sweep, fp16 NaN incident.
  - Held-out versions, history ablation, calibration, top-k.
  - Phase/branching, per-opponent, smolgen bias maps, belief/recapture.
- The parity audit matrix (`docs/obscuro_parity.md`) and the 18-finding table.
- Reproducibility:
  - `docs/SETUP_FROM_FRESH_CLONE.md`, `docs/OBSCURO_RUNBOOK.md`,
    `bots/obscuro_native/make_submission.py`.
  - Match commands from AGENTS.md.
  - Experiment output folders under `out/experiments/`.
- RL appendix: PPO and PSRO recipe tables (RL §79–80), common-opponent table.
