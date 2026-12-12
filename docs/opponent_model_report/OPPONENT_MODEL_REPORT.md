# Predicting opponent moves under fog of war: a transformer opponent model

*Report section for the final write-up. All numbers come from our training logs (`out/opponent/*/metrics.jsonl`, `result.json`), the decision log `docs/OPPONENT_MODEL_TRAINING.md`, and a fresh out-of-time evaluation run for this report (Section 6). Figures are in `figures/`; the scripts that made them are in `scripts/`.*

---

## 1. Summary

We trained a 19.7M-parameter transformer to predict the next move of a strong (≥1700 Elo) fog-of-war chess player, **using only what that player could see**. Because the input is the mover's own observation history, we can rebuild it for any hypothetical true board, so the model's probabilities become a likelihood over boards in our belief state:

  w(board) ← w(board) · π(opponent's move | what the opponent would have seen if this board were true)

Headline results for the final model (big_v3):

| | uniform over legal moves | **big_v3** |
|---|---|---|
| Internal test set (128,559 moves, random game split) | 3.351 nats | **1.762 nats**, top-1 46.1%, top-5 81.6% |
| Fresh out-of-time set (3,458 moves, 83 games played *after* the data download) | 3.477 nats | **1.741 nats**, top-1 47.8%, top-5 81.5% |
| Calibration (expected calibration error of the top-1 probability, fresh set) | | **0.012** |

The model cuts the per-move log-loss roughly in half versus uniform, which means it assigns the move actually played about **e^(3.48−1.74) ≈ 5.7× more probability** than a uniform guess. It generalises to games played after the training snapshot with no degradation. It is well calibrated without temperature scaling (fitted T = 1.006–1.033). Plugged into the belief, the true board landed in the search's 128-board root sample **87% of the time vs 36% uniformly**. Replaying 38 arena losses where we captured into a hidden defender, the model-weighted bot repeated the losing capture **12/38 times vs 23/38** for the deployed bot.

---

## 2. Motivation

Our bot (an Obscuro-style reimplementation) searches a sample of boards drawn from its belief: the set of true positions consistent with everything we've observed. In the deployed version every consistent board is equally likely. That is wrong in an informative way. Strong opponents don't play uniformly at random, so a board on which the opponent's last few moves would have been *sensible* should get more weight than one on which they'd have been absurd.

Another team's oracle experiment showed that belief quality is worth far more than compute: **+120 to +300 Elo for a better belief vs +22 Elo for doubling think time**. That made the opponent model the highest-leverage piece of work available. We used their deck as evidence, not as a blueprint. Section 4 says where we deliberately differ.

---

## 3. Data

| | |
|---|---|
| Source | Arena replays via `download_games.py --min-elo 1700 --require either` |
| Games | 210,850 games where at least one side was rated ≥ 1700 (leaderboard snapshot 2026-12-08 02:34 UTC) |
| Examples | ~13.7M decisions by a ≥1700 mover (the weaker side's moves are dropped) |
| Split | 98 / 1 / 1 **by game**: 126,264 validation and 128,559 test decisions |

**Design decisions and why:**

- **Only the mover's information, never the true board.** Each example is the mover's own observation before each of its last 8 decisions, plus the moves it made. This is the property everything else depends on: at play time we don't know the true board, but for each *hypothesised* board we can replay its history and reconstruct exactly what the opponent would have seen. A model that peeked at the true board would score well offline and be unusable online.
- **Window of 8 decisions, not the whole game.** This gives a fixed, small input. Recent views carry most of what drives the next move, and the model has to run on hundreds of belief boards per opponent move. Section 6.3 shows the history matters a lot.
- **Legal-move mask from the mover's position.** The referee's pseudo-legal moves depend only on the mover's own pieces and what blocks them, so the mask is also available for every hypothesised board at inference.
- **Target = from·64 + to (4,096 classes).** Promotions share their from/to class. At inference the queen promotion takes that class's probability and under-promotions get 1% of it.
- **Black mirrored to look like White.** Ranks are reversed and colours swapped, so one model serves both colours without learning everything twice.
- **Strong movers only (≥1700).** We want a model of the opponents that matter. A "require either" filter was added because the original script only kept games where *both* sides qualified, which threw away many games against weaker bots that still contain strong-side moves.
- **Split by game, randomly, not by move and not by date.** Moves within a game are highly correlated, so a by-move split would leak. We didn't expect much drift over the few weeks of data, so a temporal split wasn't needed. Section 6 confirms this: the out-of-time set scores the same as the random test set.
- **Every replay is re-simulated and checked** against every recorded board, so a malformed replay is skipped instead of producing wrong legal masks (0 skipped in practice).
- **Opponent identity features: deliberately left out.** The other team gained from per-team expert models. But a general model transfers well, the arena doesn't tell you who you're playing, and identity inference adds a whole second system. We left it as future work (see Section 6.5 for how much predictability varies by team).
- **Parsed dataset cached to `.npz`.** Re-parsing 210k replays takes a long time. The cache records its Elo cutoff and mirroring setting and refuses to load under different settings.

---

## 4. Model

**Summary:** a 10-layer pre-norm transformer over 64 square tokens (d = 256, 8 heads, MLP×4), with a position-dependent attention bias (smolgen) and a bilinear from→to move head. It has 19,706,880 parameters and costs ~1.27 GFLOP per forward pass.

### 4.1 Notation and input

One example is one decision by the mover. Let W = 8 be the window. The input is:

- **Views** V ∈ {0,…,14}^{W×64}. V[t, s] is what the mover saw on square s before its t-th most recent decision (t = W is the current one). The 15 symbols are the 12 piece types (`PNBRQKpnbrqk`), `-` (a square the mover can see and that is empty), `?` (a square the mover cannot see), and PAD (a time slot before the game started). Black's views are mirrored (rank r → 7 − r, colours swapped), so the mover always "plays White".
- **Own moves** m_1,…,m_{W−1}, with m_t = (from_t, to_t): the move the mover made after view t. The current move is the target, so it is not an input.
- **Legal mask** A ∈ {0,1}^{64×64}. A[f, g] = 1 if moving from square f to square g is pseudo-legal for the mover. It is computed from the mover's own pieces and the squares that block them, so it is available for any hypothesised board.
- **Target** y = (f*, g*), one of 4,096 from/to classes.

### 4.2 Tokenisation: 64 square tokens instead of 512

The obvious design is one token per (time, square): 8 × 64 = 512 tokens. We instead **fold time into the token**, using one token per square. Token s is

  x_s⁽⁰⁾ = Σ_{t=1}^{W} E_t[V[t, s]] + P · φ_s + e_s

where:

- **E_t ∈ ℝ^{15×d} is a separate embedding table for each time slot** (implemented as one table of 8 × 15 rows indexed by t·15 + V[t, s]). "A knight was on f3 three moves ago" and "a knight is on f3 now" therefore get different vectors, and their sum encodes the square's whole recent history.
- **φ_s ∈ {0,1}^{2(W−1)+2} = {0,1}^{16} are move and legality flags:**
  - φ_s[t] = 1 if s was the origin of own move t (7 flags),
  - φ_s[W−1+t] = 1 if s was its destination (7 flags),
  - φ_s[14] = 1 if s is a legal origin now (Σ_g A[s, g] > 0),
  - φ_s[15] = 1 if s is a legal destination now (Σ_f A[f, s] > 0).

  P ∈ ℝ^{d×16} is a learned projection.
- **e_s ∈ ℝ^d is a learned absolute square embedding.** Smolgen (4.4) supplies the relative geometry.

**Why:** attention cost grows with the square of the sequence length, so 64 tokens instead of 512 is **64× cheaper** in attention and 8× cheaper in every per-token layer. That matters because the model runs on hundreds of hypothesised boards per opponent move on 2 CPUs. What we give up is the ability to attend between *time steps* of one square. The summed per-slot embeddings keep each square's history, and the move flags record what the mover did, which we judged to be the information that matters. The history ablation (Section 6.3) shows the model does use the folded-in history.

### 4.3 Transformer block (pre-norm)

Each of the L = 10 blocks maps X ∈ ℝ^{64×d} to

  Y = LN₁(X)
  X' = X + MHA(Y; B(Y))
  X'' = X' + W_down · GELU(W_up · LN₂(X'))

with W_up ∈ ℝ^{4d×d} and W_down ∈ ℝ^{d×4d}. No Linear layer in the trunk has a bias, and dropout is 0, since the data is large and one-pass-ish. B(Y) is the smolgen bias (4.4), computed from the same normalised input as the attention.

**Attention with an additive pair bias.** For head h (d_h = d/H = 32):

  Q_h = Y W_Q^h, K_h = Y W_K^h, V_h = Y W_V^h
  S_h = Q_h K_hᵀ / √d_h + B_h(Y), with B_h(Y) ∈ ℝ^{64×64}
  MHA(Y) = Concat_h(softmax(S_h) V_h) W_O

All 64 squares attend to all 64. There is no causal mask, since a board has no left-to-right order.

**Why pre-norm rather than post-norm.** The original transformer uses post-norm, X' = LN(X + Sublayer(X)). With LN inside the residual path, the gradient to early layers passes through every LN. Deep post-norm stacks are known to need careful learning-rate warmup and are prone to divergence early in training. Pre-norm keeps an **identity path from every layer to the output** (X_L = X_0 + Σ_ℓ F_ℓ(LN(X_ℓ))), which trains stably at depth without tuning. We needed that: we could only afford one or two full runs, used a relatively new optimizer (Muon) and trained in mixed precision. Pre-norm is also the default in modern LLMs (GPT-2 onward, LLaMA).

**The known cost of pre-norm** is that nothing normalises the residual stream itself, so its magnitude tends to grow with depth. Our first fp16 run overflowed at ~step 4k (Section 5.3), and growth of the residual stream and of the uncapped smolgen bias are the prime suspects. Moving to bf16 (fp32's exponent range) removed the symptom. As structural fixes we added optional **sandwich norm** (an extra LN on each sublayer output before the residual add, as in Gemma 2/3), **QK-norm** (LN on each head's q and k, bounding Q Kᵀ) and a **soft cap on smolgen**, B ← c·tanh(B/c). They are off by default so that the trained checkpoints keep their architecture, and are untested at scale.

### 4.4 Smolgen: a position-dependent attention bias

**The problem it solves.** Plain attention only knows geometry through the absolute square embeddings e_s. A layer that wants "attend along this diagonal" must express it as a dot product of learned embeddings, separately in every layer and head. Chess move geometry (ranks, files, diagonals, knight jumps) is highly structured. *Which* lines matter also depends on the position: an open file, a pinned piece, a fogged region.

**Three options, in increasing expressiveness (all implemented, `--pair-bias`):**

1. `none`: S_h = Q_h K_hᵀ/√d_h.
2. `static`: a learned table B_h ∈ ℝ^{64×64} per layer and head. This captures fixed geometry (like a relative-position bias), but it is the same for every position.
3. **`smolgen`** (default, from Leela Chess Zero): B_h is *generated from the current position* in every layer.

**Smolgen's forward pass** in one layer, given the normalised tokens Y ∈ ℝ^{64×d}:

  z = vec(Y C) ∈ ℝ^{64·32}, with C ∈ ℝ^{d×32} compressing each square to 32 features
  u = LN(SiLU(W_s z + b_s)) ∈ ℝ^{256}, a whole-board summary
  v_h = LN(SiLU(W_p^h u + b_p^h)) ∈ ℝ^{256}, one vector per head
  B_h = reshape_{64×64}(G v_h)

**G ∈ ℝ^{4096×256} is a single matrix shared by all 10 layers** (as in Leela). Conceptually, G's 256 columns are a learned dictionary of 64×64 "attention templates". Each layer and head builds its bias as a position-dependent mixture of those templates, with weights v_h. Sharing G means the geometry is learned once and reused. **G is zero-initialised**, so B ≡ 0 at step 0 and training starts as plain attention. The model only grows a bias where it lowers the loss. This avoids random large biases at initialisation destabilising early training.

**Why it's worth it.** Leela reports that smolgen improves playing strength more than adding depth does. In our model it learned exactly the intended structure (Section 6.6, Figure 12): by the last layer, separate heads attend along rank and file, along diagonals and to knight-jump squares. Its magnitude grows with depth (std 0.18 in layer 1 vs 0.9–1.1 in layers 6–10), so the deeper layers lean on geometry more.

**What it costs.** Smolgen is cheap in FLOPs but heavy in parameters. Its two dense maps (2,048→256 and 256→8·256) cost ~1.06M parameters per layer, plus 1.05M for the shared G. That is **11.6M of the 19.7M parameters (59%)**, yet only ~16% of the forward FLOPs.

| component | parameters | FLOPs per forward (all layers) |
|---|---|---|
| token embeddings + flags + square emb. | 51k | negligible |
| attention (QKV + output), 10 layers | 2.62M | 377M (incl. 64×64 score/value products) |
| MLP, 10 layers | 5.24M | 671M |
| smolgen (per-layer maps + shared G) | 11.65M | 199M |
| move head (q, k) | 131k | 19M |
| **total** | **19.71M** | **≈1.27 GFLOP** |

An ablation of `none` vs `static` vs `smolgen` at equal compute is on the future-work list. We had budget for one architecture at full scale and chose the one with the strongest external evidence.

### 4.5 Move head: bilinear from × to

After the final LN, X̂ = LN(X^{(L)}), the head projects each square into a "from" query and a "to" key:

  q_f = W_q x̂_f / √d, k_g = W_k x̂_g, ℓ(f, g) = ⟨q_f, k_g⟩ for f, g ∈ {0…63}

which gives 4,096 logits. We then mask and normalise over legal moves only:

  π(f, g | input) = A[f, g] · exp(ℓ(f, g)/T) / Σ_{f', g'} A[f', g'] · exp(ℓ(f', g')/T)

**Why bilinear.** A move is a relation between two squares, and the trunk already produces one contextual vector per square. The bilinear form scores every pair at once with only 2·d² = 131k parameters. A flat linear head from 64·d features to 4,096 classes would need 67M parameters and would have to learn the same geometry separately for every move. It is the same factorisation Leela uses for its policy head.

**Why divide by √d before the dot product.** Mathematically it's the same as dividing ℓ afterwards. But in 16-bit arithmetic the un-scaled sum of 256 products can overflow before the division happens, so we scale q first.

**Why softmax over legal moves only.** The belief needs π(move | board) *conditional on that board*. Spending probability on illegal moves would make likelihoods incomparable between boards with different legal sets. It would also waste model capacity on learning legality, which the referee already gives us for free.

**Promotions** share their from/to class. At inference a queen promotion takes the class probability and under-promotions get 1% of it.

**Temperature and floor at inference.** We use the T fitted on validation (≈1.0–1.03), and mix in a uniform floor: π_ε = (1 − ε)π + ε/|A| with ε = 0.02. Then log π_ε ≥ log(ε/|A|) > −∞, so one surprising opponent move can never zero out the true board's weight.

### 4.6 Design choices we considered and rejected

- **CNN trunk** (the classic AlphaZero/Leela-v1 residual tower). A CNN is faster per parameter on CPU, but it needs depth to carry information across the board. A 3×3 kernel needs ~4 layers to link opposite corners, while attention does it in one. Fog of war needs exactly this long-range inference ("the piece that vanished on a1 is probably attacking h8"), and Leela itself moved from CNNs to transformers for strength at equal compute.
- **512 (time × square) tokens.** This is more expressive across time but 64× the attention cost. See 4.2.
- **Feeding the true board.** It is not computable at inference for a hypothesised board, so it would leak information the model can't have.
- **Opponent-ID embedding.** Deferred. See Sections 3 and 8.

---

## 5. Training

### 5.1 Objective and optimisation

- **Loss:** cross-entropy of the played move, with the softmax over **legal moves only**. This is exactly the π(move | board) the belief multiplies by, so the training objective and the use case coincide.
- **Calibration matters more than accuracy here,** because the weights multiply across many moves. An over-confident model would collapse the belief onto wrong boards. After training we fit a temperature on validation and store it in the checkpoint. It came out at 1.006 (v1), 1.009 (v2) and 1.033 (v3), so the raw model was already calibrated (confirmed in Section 6.4).
- **Uniform floor at inference:** π = (1 − ε)·softmax + ε/|legal| with ε = 0.02, so one surprising move can never zero out the true board.
- **Optimizer: Muon + AdamW.** Muon (orthogonalised momentum) for the 2-D weight matrices in the transformer blocks and the q/k head. AdamW for embeddings, norms, the flag projection and smolgen's shared output map. Muon's `match_rms_adamw` scaling lets one learning-rate schedule drive both. Muon is the current strong default for small transformers. Linear warmup (500 steps), cosine decay, gradient clipping at 1, weight decay 0.01. The best checkpoint is chosen by full validation NLL every 2,000 steps.

### 5.2 Learning-rate sweep

Three 10-minute runs on a 20k-game snapshot (1.17M training decisions) on a MacBook GPU, batch 128:

![LR sweep](figures/fig04_lr_sweep.png)

| run | Muon / Adam lr | test NLL | top-1 | top-5 |
|---|---|---|---|---|
| **lr01** | **0.01 / 1.5e-4** | **2.459** | **32.9%** | **61.8%** |
| lr02 | 0.02 / 3e-4 | 2.505 | 32.2% | 60.5% |
| lr04 | 0.04 / 6e-4 | 2.594 | 30.3% | 58.1% |

The lowest rate led at every check. The highest plateaued early. These runs only see the first ~100k examples, so this tunes the early phase. With only enough compute for one or two full runs, it was cheap insurance against wasting a 9-hour run on a bad learning rate.

### 5.3 Engineering for a laptop-class budget

Everything was trained on Apple-silicon Macs (MacBook Air M4 for tests, a 24 GB Mac mini for the big runs). Several decisions were driven by that:

- **Memory.** Our first test runs crashed the MacBook. One training step at batch 512 needs ~6.1 GB, and Apple silicon shares RAM between CPU and GPU. The dataset builder also held each decision as Python lists (~2.1 KB each). Fixes: compact per-game numpy arrays (~0.4 KB per decision), batch 128 → 256 on the mini, a GPU memory watermark, and a watchdog that kills training if swap grows past 1 GB or free disk drops below 3 GB.
- **Mixed precision.** fp16 autocast with loss scaling was 1.8× faster on MPS (374 vs ~210 examples/s). But it overflowed (next item), so we use **bf16**, which has fp32's exponent range. That gave ~765 examples/s on the mini (≈ 9 h for 2 passes).
- **The fp16 overflow.** About 1–1.5 h into the first full run the loss became NaN. Most likely activations in the residual stream or the uncapped smolgen bias grew past fp16's 65,504 limit. GradScaler then skipped every update and the run burned ~2 more hours frozen. `best.pt` was safe because NaN never compares lower. Fixes: bf16 by default, `--nan-patience 200` to abort after 200 non-finite steps, and the move head now scales q *before* the dot product. We also added `--qk-norm`, `--smolgen-cap` and `--sandwich-norm` as optional stabilisers (off by default so old checkpoints still load; untested at scale).

![fp16 NaN incident](figures/fig05_fp16_nan_incident.png)

### 5.4 The three big runs

| run | init | Muon / Adam lr | steps (2 passes) | wall time | best val NLL | test NLL | test top-1 | test top-5 |
|---|---|---|---|---|---|---|---|---|
| big_v1 | scratch | 0.01 / 1.5e-4 | 97,718 | 9.1 h | 1.910 | 1.915 | 42.7% | 77.6% |
| big_v2 | big_v1 | 0.005 / 7.5e-5 | 97,718 | 9.0 h | 1.794 | 1.800 | 45.3% | 80.7% |
| big_v3 | big_v2 | 0.0025 / 3.75e-5 | 97,718 | 8.9 h | **1.755** | **1.762** | **46.1%** | **81.6%** |

![Loss over steps](figures/fig01_loss_over_steps.png)

![Accuracy over steps](figures/fig02_accuracy_over_steps.png)

What the curves show:

1. **big_v1 was under-trained.** Validation NLL was still falling about 0.007 per 1,000 steps until the cosine tail flattened it, and train ≈ validation (no overfitting). So instead of starting over we **continued from the checkpoint** with a fresh optimizer and a halved learning rate, twice. This is effectively a warm-restart (SGDR-style) schedule spread over three runs.
2. **Each restart bumps the loss up first** (v2 starts at 2.05 vs v1's final 1.91; v3 at 1.89 vs 1.79). The fresh warmup to a higher learning rate kicks the weights out of the sharp minimum the cosine tail had settled into. The loss then recovers past the previous best within roughly the first half of the run.
3. **Diminishing returns:** v1→v2 bought −0.116 val NLL, v2→v3 only −0.044.
4. **Memorisation is starting.** By v3 the model has seen each game ~6 times. At v3's second-pass boundary (step ~48.9k), the train loss drops by 0.061 while validation drops only 0.016, the classic signature of re-seeing data. The end-of-stage train/val gap grew from 0.03 to 0.06:

![Train vs val gap](figures/fig03_train_val_gap.png)

**Conclusion: the next lever is more data, not more passes.** That means games played since the Dec 8 download, or a lower Elo cutoff with an Elo feature.

---

## 6. Evaluation on a fresh, out-of-time held-out set

The internal test set is a random 1% of games from the same download. To check generalisation more honestly, we built a second test set that **could not have been in training**: arena games against our bot that were **played after the training snapshot** (2026-12-08 02:34 UTC → 2026-12-10 01:28 UTC). From those games we took every move by the opponent, kept only opponents rated ≥1700 (the training population), and dropped our own bot's moves.

- **83 games, 3,458 opponent decisions, 24 distinct teams.**
- A second set of 50 games against opponents below 1700 or unrated (2,202 decisions) tests transfer to weaker players.
- Caveat: these are games our v5 bot *lost* (that's what `losses.py` had downloaded), so the set over-represents strong opponents and long games. Uncertainty is shown with 95% bootstrap intervals that resample *games*, since moves within a game are correlated.

### 6.1 Each version is better, and the gain holds out of time

![Held-out comparison](figures/fig06_heldout_versions.png)

| model | fresh-set NLL [95% CI] | top-1 | top-5 |
|---|---|---|---|
| uniform | 3.477 | 3.3% | 16.5% |
| big_v1 | 1.894 [1.837, 1.953] | 45.2% | 77.7% |
| big_v2 | 1.782 [1.714, 1.847] | 47.1% | 80.4% |
| **big_v3** | **1.741 [1.675, 1.805]** | **47.8%** | **81.5%** |

The intervals overlap because some games are simply harder than others. On the *same* games, the paired differences are clear: **v3 beats v1 by 0.153 nats [0.130, 0.176] and v2 by 0.041 nats [0.029, 0.052]**. The fresh-set NLL (1.741) is no worse than the internal test NLL (1.762). Over these few days we see **no temporal drift**, which supports the random-split decision.

Against **weaker (<1700 or unrated) opponents** big_v3 scores 1.966 NLL and 41.8% top-1 (uniform 3.419). That is still a huge improvement over uniform, but worse than on its target population, as expected for a model of strong play.

![Top-k](figures/fig09_topk_curve.png)

The played move is the model's first choice almost half the time, in its top 5 over 80% of the time, and in its top 10 92% of the time, out of ~34 legal moves on average.

### 6.2 Where is play predictable?

![Phase and branching](figures/fig10_phase_and_branching.png)

- **Openings are very predictable** (NLL 1.12 in plies 0–9, 1.28 in plies 10–19). Bots have stable opening repertoires and little hidden information has built up yet.
- **The middlegame is hardest** (NLL 1.99–2.13 in plies 40–79), where fog is thickest and the tree is widest. It eases slightly in long endgames (80+).
- Top-1 accuracy stays at 43–50% whether the mover has 15 or 45+ legal moves, while uniform drops from 12% to 2%. The model is not just exploiting positions with few options.

### 6.3 How much does the history window matter?

We masked the older views at test time and gave big_v3 only the last k ∈ {1, 2, 4, 8} decisions:

![History ablation](figures/fig07_history_ablation.png)

| views given | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| NLL | 2.583 | 2.168 | 1.943 | 1.741 |
| top-1 | 27.5% | 38.0% | 42.9% | 47.8% |

History is doing real work: each doubling of the window is worth ~0.2–0.4 nats. Caveat: the model was trained with the full 8-view window except at the very start of games, so a short window in mid-game is partly out-of-distribution, and this ablation overstates the value of history somewhat. The clean version of this experiment is training separate models at windows 4 / 8 / 16. That is listed as future work, and the curve suggests 16 could still help.

### 6.4 Calibration

![Calibration](figures/fig08_calibration.png)

When big_v3 says its top move has probability p, that move is played about p of the time across the whole range (**ECE = 0.012**). This is the property the belief update actually relies on: since weights are products of these probabilities over many moves, systematic over-confidence would compound. The confidence histogram is broad. Many positions are genuinely ambiguous (top move < 30%), while a minority are near-forced (> 90%).

### 6.5 Predictability by opponent

![Per opponent](figures/fig11_per_opponent.png)

Opponent teams differ substantially: from 1.46 nats per move (Preface, 8 games) to 1.98 (Troup, 3 games), all against a uniform baseline of ~3.4–3.6. Per-team samples are small, but the spread suggests that per-opponent adaptation (opponent ID inference + experts or fine-tuning) has real headroom. It is the natural next step we deliberately deferred.

### 6.6 What did smolgen learn?

We averaged the smolgen attention bias over held-out positions and plotted, for each head, the bias from the square d4 to every other square:

![Smolgen bias](figures/fig12_smolgen_bias.png)

In the first layer the biases are mostly diffuse. By the last layer several heads have learned clean **chess geometry with no hand-coding**: head 2 attends along d4's **rank and file** (rook lines), head 6 along its **diagonals** (bishop lines), and heads 3 and 7 focus on **knight-jump squares** (c6, e6). The bias also grows with depth: its spread rises from 0.18 in layer 1 to 0.9–1.1 in layers 6–10. Later layers lean on geometry more. This is the inductive bias we added smolgen for, and it also explains the fp16 overflow: the uncapped bias is one of the larger activations in the network.

---

## 7. From model to bot

**Integration into the belief (Rust).** Each belief state carries a log-weight. When the opponent moves, a child state gets parent log-weight + log π(move | parent). Several histories reaching one state are summed (log-sum-exp). Our own moves, repairs and subsampling carry weights unchanged. The last 8 opponent views aren't stored: each state keeps its full move path, and `opponent_queries` replays it to rebuild the opponent's views in exactly the training format. A test checks that this matches the dataset encoder for a whole game. Rebuilding is cheap: 0.3 s for 51k states.

**An idea that didn't work.** We hoped many belief states would share the same opponent view, so the model would only need to run once per distinct view. On a real game, **51,154 states gave 51,154 distinct views**: the states differ precisely in where the opponent's own pieces are, which the opponent always sees.

**Cost and the top-K compromise.** The 10-layer model costs ~5.7 ms per state on a contended CPU, ~290 s for a 51k-state belief, far beyond a 5 s move. So each opponent move scores only the **256 heaviest states** with the model, and every other state gets uniform odds. Further speed-ups:
- **ONNX Runtime** (preinstalled in the arena) with int8 dynamic quantisation: 24 MB instead of 79 MB. On 2,048 decisions int8 changed NLL by +0.004 and agreed on the top move 94.9% of the time.
- **Scoring in batches of 32** instead of 256: same speed, ~0.5 GB less peak memory. This kept us under the arena's memory valve.
- **Prefetch during the opponent's turn:** right after we move, a background thread applies our move to every belief state and scores the 512 heaviest states while the opponent thinks. On replays this covered 91% of the next step's queries, and in a 50-ply test game every model step was fully cached, giving ~0.7 s per move back to search.

**How the search uses the weights.** Two variants were built:
- *Fresh roots + KL gadget:* half of the 128 searched roots are drawn by model weight, and the KL root gadget uses the weights as its prior.
- *Carry-weighted + KL (the "model version"):* this keeps the deployed tree reuse; half of the root top-up is drawn by weight, and each root group's KL prior is the summed model weight of the belief states it holds.

### 7.1 Belief-level and replay results

![Belief and recapture](figures/fig13_belief_and_recapture.png)

- **Belief test** (big_v1, 4 replayed games): the true board's weight averaged a **10.5× (median) lift** over its uniform share. It was favoured at 86% of checkpoints and **never pruned**. In beliefs with more than 64 states (median 593), the true board was among the 128 boards searched **87% of the time vs 36%** with uniform sampling.
- **Capture-into-a-hidden-defender losses.** The biggest bucket of our 171 v5 arena losses was losing a piece to an unseen attacker (82 games), often a queen or rook capturing onto a square a hidden piece defends (38). Replaying those 38 decisions: in one traced example, the defending rook was on its true square in only **7%** of the uniform belief. With model weights, the share of boards on which the real recapture is possible jumped (e.g., 9→87%, 24→88%, 43→98%). The model-weighted bot **repeated the losing capture 12/38 times vs 23/38** for the deployed bot. Giving the deployed bot more think time did not fix it (24/38 at 10 s). It is a belief problem, not a search-depth problem.

### 7.2 Arena-condition matches (so far)

All matches at tournament settings (180+2 clock, 5 s search cap):

| match | result | note |
|---|---|---|
| big_v1 vs deployed (20 games) | 12–8 | **Invalid as a model test:** both sides used carry root sampling, which never read the weights. Kept as a lesson; the driver now refuses that combination. |
| fresh + KL + big_v1 vs deployed (20 games) | 10.5–9.5 (≈ +17 Elo, 95% CI −92 to +130) | Even, despite searching ~21% fewer nodes (model time plus no tree reuse). |
| carry-weighted + KL + big_v2/v3 ("model version") vs deployed | in progress | Run with `./mm`; expected to remove the node-count handicap. |

Twenty games can only detect large effects; about 60 games are needed to get the interval to roughly ±90 Elo. **The offline and belief-level evidence is strong; the arena Elo gain is not yet established.**

---

## 8. What we'd do next

1. **More data rather than more passes.** Download games since Dec 8 and continue from big_v3.
2. **Opponent identification + adaptation.** Section 6.5's per-team spread suggests a posterior over opponent styles (or per-team LoRA/fine-tuned heads) could add significant predictability.
3. **Window sweep (4 / 8 / 16) trained properly.** The test-time ablation suggests longer history may still help.
4. **A distilled small model** for the states beyond the top 256, so every state gets a model-based weight instead of uniform.
5. **Tune the uniform floor ε** (0 / 0.005 / 0.02 / 0.05 / 0.1) on the belief test. Remaining open question: handling opponent moves we only see partly (we see their effects, not the move itself) by summing π over all consistent moves.
6. **≥60-game arena matches** of the model version vs deployed to get a real Elo estimate.

---

## Appendix A: reproducing the figures

- Training curves (Figures 1–5) come straight from `out/opponent/{big_v1,big_v2,big_v3,test_lr0*}/metrics.jsonl`. big_v1's file contains the failed fp16 attempt followed by the bf16 restart; the scripts split them at the step reset.
- The fresh held-out set is built by `scripts/build_heldout.py`. It takes arena replays from `losses/` created after the snapshot time in `game_data_1700/_metadata/last_run.json`, keeps opponents rated ≥1700 in `player_elos.json`, and drops our own team's moves.
- `scripts/evalset.py` evaluates big_v1/v2/v3 with their fitted temperatures and saves per-decision results. `plots*.py` and `smol.py` make the figures. `summary.json` holds every number quoted in Section 6.

## Appendix B: final model configuration (big_v3)

```
window 8 · layers 10 · dim 256 · heads 8 · mlp_ratio 4 · dropout 0
pair_bias smolgen (32 features/square, 256 hidden, shared 256→4096 map)
qk_norm off · sandwich_norm off · smolgen_cap off
batch 256 · bf16 autocast (MPS) · Muon 0.0025 / AdamW 3.75e-5 · wd 0.01
warmup 500 · cosine · grad clip 1 · 2 passes · init big_v2 · temperature 1.033
19,706,880 parameters · fp32 ONNX 79 MB · int8 ONNX 24 MB
```
