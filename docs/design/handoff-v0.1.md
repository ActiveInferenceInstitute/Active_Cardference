# GNN-Cards: An Active Inference Framework for Card Games
## Developer Handoff Specification, v0.1 (2 November 2026)

Prepared for: Active Inference Institute / GNN contributors
Scope: a deck-generic card-game engine, a thin game orchestration layer, GNN specifications for active inference agents in card games, Monte Carlo validation against classical results, and fair, high-throughput, CPU-parallel benchmarking of active inference agents against classical and learned strategies.

---

## Table of Contents

1. Executive summary
2. Goals, non-goals, and design principles
3. Prior work landscape (annotated)
4. System architecture
5. Layer 1: Deck algebra and card primitives
6. Layer 2: Zones, operations, and the event log
7. Layer 3: Game definition language (GDL-Cards) and thin orchestration
8. Layer 4: Agent interface and strategy zoo
9. Layer 5: GNN specifications for card-game agents
10. Active inference math for card games
11. Classical Monte Carlo validation suite (golden results)
12. Benchmarking protocol: fairness, variance reduction, statistics
13. Throughput and parallelism (CPU first)
14. Randomness, reproducibility, and provenance
15. Game catalog and milestones
16. Testing strategy
17. Repository layout and coding standards
18. Risks and open questions
19. Full bibliography
Appendix A: Example GNN files
Appendix B: Interface stubs (Python)
Appendix C: Glossary

---

## 1. Executive summary

We are building a framework in which:

- A **deck** is data (a multiset of cards over typed attributes), not code. The standard 52-card French deck, 54-card deck with jokers, 32-card Piquet/Skat deck, 24-card Euchre deck, 40-card Italian/Spanish decks, 48-card Pinochle, 78-card Tarot, Hanafuda, UNO (108), Hanabi (50), shoe-of-N-decks, and fully custom decks (e.g., Leduc's 6 cards, Kuhn's 3 cards) are all instances of one schema.
- **Operations** (shuffle, cut, deal, draw, burn, peek, reveal, play, discard, return, reshuffle-discard) are pure, seeded, logged transitions on **zones** (deck, hand, board, discard, muck, pot-like counters), each with explicit **visibility** (who can see what).
- **Games** (Blackjack, Texas Hold'em, Kuhn, Leduc, Five-card draw, Baccarat, War, Crazy Eights/UNO, Hearts, Gin Rummy, Klondike, Skat, Bridge play, Hanabi, Cribbage, Liar's-deck variants) are thin rule modules composed from those operations and a small phase/turn state machine.
- **Agents** are anything implementing `act(observation, legal_actions) -> action`. Active inference agents are **generated from GNN files** (Smékal and Friedman, 2023), rendered to pymdp / JAX / RxInfer / ActiveInference.jl backends through the existing GNN pipeline.
- **Validation**: the engine must recapitulate known exact/Monte Carlo results (five-card hand frequencies, Hold'em preflop equities, blackjack house edge under specified rules, Baccarat edges, War game length distributions, shuffle mixing results, Klondike solvability bounds) before any agent benchmark is trusted.
- **Benchmarking**: tournaments with common random numbers, duplicate dealing, seat rotation, variance-reduced estimators (AIVAT-style), exploitability where computable, and confidence intervals with pre-registered sample sizes; executed at throughput on many CPU cores (process pools, vectorized NumPy/Numba kernels, optional JAX vmap).

The deliverable of the dev team is a Python package `gnn_cards` (with an optional Rust/Numba hot core), a library of GNN agent files, a validation suite, and a benchmark harness that produces reproducible reports.

---

## 2. Goals, non-goals, and design principles

### 2.1 Goals

G1. Deck-generic: any deck describable as typed attributes with multiplicities.
G2. Operation-generic: a closed set of primitive operations from which all supported games are composed.
G3. Thin orchestration: a game should be ~100–400 lines of declarative rules plus small hooks. No game-specific code in the engine core.
G4. Imperfect information first: every zone and card has visibility; every agent receives a correct information-set observation, never the true state.
G5. GNN-native agents: the canonical description of an active inference agent is a GNN file; code is rendered from it.
G6. Classical recapitulation: engine passes a golden-result suite with statistical tests.
G7. Fair benchmarking: identical randomness across compared agents, seat rotation, equal compute budgets, CI reporting.
G8. Throughput: ≥10^6 hands/minute for simple games (War, Blackjack basic strategy) on a 32-core node via vectorized/batched kernels; ≥10^4 decisions/second for active inference agents with small state spaces (batched).
G9. Reproducibility: every run is a deterministic function of (code hash, config, root seed).

### 2.2 Non-goals (v0.x)

- Real-money play, online client integration, or any casino deployment.
- GPU-first design (supported optionally via JAX, but CPU is primary).
- Superhuman no-limit Hold'em. We integrate/compare against existing solvers instead.
- A full general game playing language à la GDL-II; we target card games only.

### 2.3 Principles

- Data over code (decks, rules, and agent models are files).
- Pure functional core, imperative shell (state transitions are `state' = f(state, op, rng)`).
- Information sets are first-class (observations computed from visibility masks).
- Event sourcing (every game is a replayable log).
- Same RNG stream for all compared agents (common random numbers).
- Follow the GNN "thin orchestrator" pattern already used in the GNN pipeline, where numbered scripts delegate to modular implementations ([GNN tools docs](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/docs/gnn/operations/gnn_tools.md)).

---

## 3. Prior work landscape (annotated)

This section groups the literature the team should know. Full references are in Section 19; numbers in brackets refer to that list.

### 3.1 Active inference and GNN

- GNN expresses active inference generative models as Markdown-structured ASCII files and supports a "Triple Play" of text, graphical, and executable renderings ([Smékal and Friedman, 2023](https://danielarifriedman.com/papers/2023_GNN/full_text.md)) [1]. The current repository includes a multi-step pipeline (parse, type-check, render, execute) and renders to backends such as pymdp, with additional backends executed when runtimes are installed ([GNN repository docs](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/docs/gnn/operations/gnn_tools.md)) [2, 3].
- The GNN discrete generative model is the standard A (likelihood), B (transitions), C (log preferences), D (initial state prior), E (policy prior) parameterization ([GNN generative models doc](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/docs/active_inference/generative_models.md)).
- pymdp provides discrete-state POMDP active inference in Python (`infer_states`, `infer_policies`, `sample_action`) ([Heins et al., 2022, JOSS](https://joss.theoj.org/papers/10.21105/joss.04098)) [4]. ActiveInference.jl re-implements pymdp in Julia and adds model fitting ([Nehrer et al.](https://pure.au.dk/portal/en/publications/introducing-activeinferencejl-a-julia-library-for-simulation-and-/)) [5]. RxInfer.jl offers reactive message passing [6].
- Theory and tutorials: Friston et al. 2017 process theory [7]; Da Costa et al. 2020 discrete-state synthesis [8]; Smith, Friston and Whyte 2022 tutorial (the progression that the GNN paper re-expresses) [9]; Parr, Pezzulo and Friston 2022 textbook [10]; sophisticated inference [11]; Friston et al. 2015 epistemic value [12]; Millidge et al. on EFE origins [13]; Champion et al. on branching-time AIF / tree search [14]; Fountas et al. 2020 deep active inference with MCTS [15]; Tschantz et al. on scaling active inference [16].
- Active inference in games: analytical model of AIF agents in the iterated Prisoner's Dilemma built with pymdp ([Demekas, Heins and Klein, arXiv:2306.15494](https://arxiv.org/pdf/2306.15494v2)) [17]; multi-agent AIF and theory of mind [18, 19]. To our knowledge there is no established active inference benchmark for card games; this is the gap the project fills (treat this as a claim to re-verify during literature review).

### 3.2 Game frameworks and toolkits

- OpenSpiel: many games and algorithms, procedural extensive-form games, C++ core with Python bindings, including Kuhn and Leduc poker ([Lanctot et al., 2019](https://arxiv.org/html/1908.09453)) [20]; reproductions of MARL results [21].
- RLCard: Blackjack, Leduc, Limit/No-limit Hold'em, UNO, Dou Dizhu, Mahjong, with DQN, NFSP, CFR, DeepCFR baselines and seed-reproducibility as a design principle ([Zha et al., 2019](https://ar5iv.labs.arxiv.org/html/1910.04376); [IJCAI 2020 demo](https://ijcai.org/proceedings/2020/764)) [22, 23].
- PettingZoo (AEC multi-agent API) [24]; Gymnasium [25]; Pgx (JAX-vectorized game simulators) [26]; EnvPool (C++ batched env execution) [27]; Ray/RLlib [28, 29]; PokerKit [30]; Hanabi Learning Environment [31]; Ludii and general game playing [32, 33]; GDL-II for imperfect information [34].

### 3.3 Poker and imperfect-information game solving

- Toy games: Kuhn poker [35]; Leduc Hold'em introduced in "Bayes' Bluff" opponent modeling [36].
- CFR and family: Zinkevich et al. 2007 [37]; Monte Carlo CFR [38]; CFR+ and heads-up limit Hold'em essentially solved [39, 40]; Discounted CFR [41]; Deep CFR [42]; DREAM [43]; NFSP [44]; fictitious self-play [45]; PSRO [46]; abstraction and size measurement [47].
- Milestones: DeepStack [48]; Libratus [49]; Pluribus six-player [50]; ReBeL [51]; Player of Games / Student of Games [52].
- Evaluation: local best response [53]; DIVAT/MIVAT/AIVAT variance reduction [54, 55, 56]; duplicate poker; Annual Computer Poker Competition practice [57].
- Earlier poker AI: Billings et al. 2002 [58]; Rubin and Watson 2011 survey [59]; Chen and Ankenman Mathematics of Poker [60]; von Neumann and Morgenstern simplified poker [61].
- Hand evaluation: Cactus Kev's prime-product evaluator, 2+2 lookup tables, and perfect-hash evaluators (cite as software) [62].

### 3.4 Blackjack and casino games

- Baldwin, Cantey, Maisel and McDermott 1956 derived basic strategy [63]; Thorp 1962 "Beat the Dealer" card counting [64]; Thorp 1961 favorable strategy paper [65]; Griffin "Theory of Blackjack" [66]; Wong "Professional Blackjack" [67]; Schlesinger "Blackjack Attack" [68]; Epstein "Theory of Gambling and Statistical Logic" [69]; Ethier "The Doctrine of Chances" [70]. Baccarat analysis appears in Thorp and Walden [71] and Ethier [70].
- RL on blackjack: Sutton and Barto's Monte Carlo ES example [72]; RLCard blackjack env [22].

### 3.5 Search under imperfect information

- Perfect Information Monte Carlo (determinization), its pathologies (strategy fusion, non-locality) [73, 74]; GIB bridge [75]; Information Set MCTS [76]; MCTS survey [77]; UCT [78]; Skat state evaluation and PIMC [79, 80]; counterfactual and belief-state search.

### 3.6 Other card games

- Bridge: GIB [75]; double-dummy solvers; deep RL bidding [81].
- Hanabi: challenge paper [31]; SAD, Other-Play, SPARTA search [82, 83, 84].
- Dou Dizhu: DouZero [85]; DeltaDou [86]. Mahjong: Suphx [87].
- Klondike Solitaire: "Solitaire: Man versus Machine" [88]; solvability estimates via solvers [89].
- Hearts, Spades, Skat, Gin Rummy (EAAI undergraduate challenge) [90, 91]; Magic: The Gathering MCTS and Turing completeness [92, 93]; Hearthstone AI [94].
- War: game length/ termination analyses [95].

### 3.7 Shuffling, randomness, and Monte Carlo methodology

- Fisher–Yates [96]; Durstenfeld Algorithm 235 [97]; Knuth TAOCP Vol 2 [98]; Bayer and Diaconis riffle shuffle "seven shuffles" [99]; Aldous and Diaconis 1986 [100]; Gilbert–Shannon–Reeds model [101]; Trefethen and Trefethen 2000 [102]; Diaconis, Fulman and Holmes on casino shufflers [103].
- RNGs: Mersenne Twister [104]; PCG [105]; Philox/Threefry counter-based RNGs [106]; SplittableRandom/SplitMix [107]; NumPy SeedSequence/Generator [108]; TestU01 [109].
- Monte Carlo: Metropolis and Ulam [110]; Owen's Monte Carlo book [111]; common random numbers and variance reduction [112]; sequential testing / SPRT [113]; Elo [114]; TrueSkill [115]; α-Rank [116]; Nash averaging [117].

### 3.8 Parallel computation

- NumPy [118]; Numba [119]; JAX [120]; multiprocessing/concurrent.futures; Ray [28]; Dask [121]; EnvPool [27]; Pgx [26]; Amdahl's law [122].

---

## 4. System architecture

```
+--------------------------------------------------------------------------+
| L6  Benchmark harness: tournaments, CRN/duplicate, stats, reports        |
+--------------------------------------------------------------------------+
| L5  GNN agent layer: .md GNN files -> parse/typecheck -> render backend  |
|     (pymdp | JAX | RxInfer | ActiveInference.jl | numpy-native)          |
+--------------------------------------------------------------------------+
| L4  Agent API: act(obs, legal) | batch_act | reset | observe_outcome      |
|     Strategy zoo: random, rule-based, basic strategy, counting, CFR,     |
|     MCCFR, PIMC, ISMCTS, NFSP/DQN/PPO, LLM, external (OpenSpiel/RLCard)  |
+--------------------------------------------------------------------------+
| L3  Game orchestration: GDL-Cards YAML + hooks; phase machine; scoring    |
+--------------------------------------------------------------------------+
| L2  Zones + operations + visibility + event log (pure transitions)       |
+--------------------------------------------------------------------------+
| L1  Deck algebra: attribute schemas, multisets, encodings (int, bitmask)  |
+--------------------------------------------------------------------------+
| L0  RNG service: SeedSequence tree, counter-based streams, CRN registry   |
+--------------------------------------------------------------------------+
```

Adapters: OpenSpiel `pyspiel.Game` export, PettingZoo AEC export, RLCard env import, so existing algorithms can run on our games and our agents can run on theirs.

---

## 5. Layer 1: Deck algebra

### 5.1 Card schema

A deck schema is a list of typed attributes with domains and orderings:

```yaml
deck: french52
attributes:
  rank: {domain: [2,3,4,5,6,7,8,9,T,J,Q,K,A], order: ace_high}
  suit: {domain: [c,d,h,s], color: {c: black, s: black, d: red, h: red}}
composition: product(rank, suit)   # 52 distinct cards
multiplicity: 1
```

Composition operators:
- `product(a, b, ...)` Cartesian product.
- `union(D1, D2)` add cards (e.g., `french52 ∪ {jokerR, jokerB}`).
- `filter(D, predicate)` (e.g., Euchre: ranks 9..A; Piquet: 7..A).
- `repeat(D, n)` shoes (6-deck blackjack shoe = `repeat(french52, 6)`).
- `explicit([...])` for nonstandard decks (UNO counts, Hanabi multiplicities 3/2/2/2/1 per color, Tarot trumps, Kuhn {J,Q,K}, Leduc {J,J,Q,Q,K,K}).

Per-game **views** map attributes to game values without changing the deck: `blackjack_value(rank)`, `baccarat_value`, `cribbage_value`, `poker_rank_order(ace_low_allowed)`.

### 5.2 Encodings

- Card ID: dense int in `[0, N)` where N is number of distinct card types; physical copies tracked by count vectors (multiset) or by instance IDs `[0, M)` when identity matters (e.g., marked cards, Hanabi hints).
- Bitmask: for N ≤ 64 use `uint64` (52-card hands as bitsets enable fast evaluators); for larger N use fixed-width `uint64[k]`.
- Count vector: `int8[N]` for shoes and card counting (sufficient statistic for draws without replacement when order is unobserved).
- One-hot / multi-hot tensors for learning agents.

Requirement: every encoding has a bijective, tested round-trip.

### 5.3 Exchangeability invariant

Under a uniform shuffle, the unobserved remaining deck is exchangeable; an agent's exact posterior over the next card given observed removals is the hypergeometric/multivariate-hypergeometric law. This is the bridge between card counting [64, 66] and active inference state estimation (Section 10).

---

## 6. Layer 2: Zones, operations, event log

### 6.1 Zones

A zone has: `id`, `owner` (player or public), `ordering` (ordered stack | unordered set | fanned sequence), `visibility` (per-player mask: none | count | top | all | owner), `capacity`.

Standard zones: `deck`, `shoe`, `hand[p]`, `board` (community), `discard`, `muck`, `burn`, `tableau[i]`, `foundation[i]`, `trick`, `kitty`/`skat`. Non-card counters (chips, pot, score, tokens like Hanabi hints) are `Counters` in the same state.

### 6.2 Primitive operations (closed set)

| Op | Signature | Notes |
|---|---|---|
| `shuffle` | `(zone, method, rng)` | `uniform` (Fisher–Yates [96, 97]), `riffle_gsr(k)` [99, 101], `overhand(k)`, `csm` (continuous shuffler model [103]), `none` |
| `cut` | `(zone, position|rng)` | |
| `move` | `(src, dst, n, from=top|bottom|index|card, face=up|down)` | `deal`, `draw`, `burn`, `discard`, `play` are aliases |
| `reveal` | `(zone|card, to=players)` | changes visibility only |
| `peek` | `(card, player)` | private reveal |
| `return_and_reshuffle` | `(src, dst, rng)` | e.g., blackjack penetration reset, UNO discard recycle |
| `sort`/`arrange` | `(zone, key)` | presentation only, no info change |
| `counter_add` | `(counter, delta)` | chips, scores, hints |
| `chance` | `(distribution, rng)` | explicit chance node, logged |

Every op returns `(state', events)`; events carry public and per-player private projections. The log is the full transcript; an observation is the projection of the log for a player (perfect recall by default; optional imperfect-recall agents).

### 6.3 Shuffle correctness requirements

- Uniform shuffle must use unbiased bounded integers (Lemire's method or rejection), not modulo bias.
- Note the entropy requirement: \(\log_2 52! \approx 225.6\) bits; a single 32-bit seed cannot reach most permutations. Use a 128-bit+ seed space via SeedSequence [108] and counter-based generators [106].
- `riffle_gsr(k)` must reproduce the Bayer–Diaconis total-variation curve (≈ the "seven shuffles" cutoff for 52 cards) [99] as a validation test (Section 11).

### 6.4 Lazy dealing optimization

Because the deck is exchangeable, the engine may deal lazily: sample the next card uniformly from remaining counts at draw time instead of materializing a permutation. This must be statistically identical to eager shuffle (tested), but it breaks common random numbers across agents that draw different numbers of cards. Therefore: eager shuffle is required in benchmark mode (fixed card order per deal seed), lazy mode allowed in validation/throughput mode.

---

## 7. Layer 3: Game definition and thin orchestration

### 7.1 GDL-Cards (YAML) shape

```yaml
game: blackjack
deck: repeat(french52, 6)
players: {dealer: chance_policy, seats: 1..7}
params: {s17: true, das: true, surrender: late, bj_payout: 1.5, penetration: 0.75, max_splits: 3}
zones: [shoe, discard, hand[seat], hand[dealer]]
setup:
  - shuffle: {zone: shoe, method: uniform}
  - burn: 1
phases:
  - bet:   {actor: each_seat, actions: [bet(amount)]}
  - deal:  {ops: [deal(seat,1,up), deal(dealer,1,up), deal(seat,1,up), deal(dealer,1,down)]}
  - peek:  {hook: dealer_peek_blackjack}
  - play:  {actor: each_seat, loop_until: stand_or_bust, actions: [hit, stand, double, split, surrender]}
  - dealer:{policy: hook.dealer_rule}
  - settle:{hook: settle}
  - reshuffle_if: {cond: "shoe.count < (1-penetration)*shoe.capacity"}
hooks: blackjack_hooks.py
```

### 7.2 Orchestrator responsibilities

The orchestrator (target < 1,500 LOC) does only: load deck + game spec; run phase machine; compute legal actions via hook; apply ops; emit observations; call agents; accumulate payoffs; write log. All game knowledge lives in specs and hooks.

### 7.3 Formal model

Each game compiles to a finite (or bounded-horizon) extensive-form game with chance (the shuffle) and information sets defined by visibility, the representation used by OpenSpiel [20]. For active inference, the same game compiled for a fixed opponent policy induces a POMDP for the focal player; this is the object rendered into a GNN file (Section 9).

### 7.4 Required exports

- `to_openspiel()` so CFR/MCCFR/exploitability tools apply [20].
- `to_pettingzoo_aec()` for MARL libraries [24].
- `to_pomdp(focal_player, opponent_policies, abstraction)` producing A, B, C, D tensors and a GNN file.

---

## 8. Layer 4: Agent interface and strategy zoo

### 8.1 Interface

```python
class Agent(Protocol):
    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None: ...
    def act(self, obs: Observation, legal: LegalActions) -> Action: ...
    def observe(self, event: PublicOrPrivateEvent) -> None: ...   # optional streaming
    def end_episode(self, payoff: float) -> None: ...
    # optional batched path
    def batch_act(self, obs: ObsBatch, legal_mask: np.ndarray) -> np.ndarray: ...
    compute_budget: ComputeBudget  # declared, enforced by harness
```

### 8.2 Strategy zoo (baselines required for fair comparison)

| Family | Agents | References |
|---|---|---|
| Trivial | uniform random over legal; always-call; always-fold | — |
| Expert rule | blackjack basic strategy (rule-set specific); Hi-Lo/KO/Omega II counting with bet spread and index plays; baccarat banker-always | [63, 64, 66, 67, 68] |
| Equilibrium | exact CFR/CFR+ for Kuhn/Leduc; MCCFR (external/outcome sampling); DCFR | [37, 38, 39, 41] |
| Learned | DQN, NFSP, PPO, Deep CFR, DREAM via OpenSpiel/RLCard adapters | [42, 43, 44, 72] |
| Search | PIMC/determinization, ISMCTS, UCT on determinized states | [73, 76, 77, 78] |
| Bayesian | exact Bayes-optimal (DP over count vectors) for single-player games like blackjack; Bayes' Bluff opponent modeling | [36] |
| Active inference | GNN-specified agents (Section 9), multiple variants (pragmatic-only, epistemic+pragmatic, learning A/B, sophisticated inference, hierarchical) | [1, 4, 7, 8, 11] |
| LLM | prompted language-model players (optional; non-deterministic, flagged) | e.g. UNO cooperative play [123] |

### 8.3 Ablation ladder for active inference (must be reported)

1. AIF-pragmatic: EFE = expected utility only (equivalent to a risk-sensitive Bayesian decision maker).
2. AIF-full: risk + ambiguity (epistemic) terms.
3. AIF-learn-A: Dirichlet learning of likelihood (e.g., opponent hand-strength-to-action mapping).
4. AIF-learn-B: Dirichlet learning of transitions (opponent policy).
5. AIF-SI: sophisticated inference (recursive beliefs about future beliefs) [11].
6. AIF-hier: hierarchical (e.g., session-level opponent type over hand-level states).
7. AIF+tree search: branching-time / MCTS-style policy evaluation for long horizons [14, 15].

---

## 9. Layer 5: GNN specifications for card-game agents

### 9.1 GNN section usage

Use the standard GNN file sections (confirm against current repo spec before implementation): `GNNSection`, `GNNVersionAndFlags`, `ModelName`, `ModelAnnotation`, `StateSpaceBlock`, `Connections`, `InitialParameterization`, `Equations`, `Time`, `ActInfOntologyAnnotation`, `ModelParameters`, `Footer`, `Signature` ([GNN overview](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/docs/gnn/gnn_overview.md)).

### 9.2 Card-specific GNN extensions (proposed, namespaced `cards:`)

Keep core GNN untouched; add an optional section `## CardGameBinding` that the gnn_cards renderer reads:

```
## CardGameBinding
cards:game=blackjack
cards:deck=repeat(french52,6)
cards:rules=s17,das,late_surrender,bj=3:2,pen=0.75
cards:focal_seat=0
cards:state_factor[s_f0]=player_total_soft   # binds hidden factor to engine feature
cards:state_factor[s_f1]=dealer_hole_class
cards:state_factor[s_f2]=shoe_count_bucket(true_count, bins=[-inf,-2,0,2,4,inf])
cards:obs_modality[o_m0]=player_total_observed
cards:obs_modality[o_m1]=dealer_upcard
cards:obs_modality[o_m2]=outcome(win,lose,push,bj,ongoing)
cards:control[u_c0]=action(hit,stand,double,split,surrender)
cards:A_source=derived    # compute A from deck combinatorics
cards:B_source=derived    # compute B from exact draw probabilities
cards:C_source=payoff_to_logpref(beta=1.0)
```

Key design choice: A and B for card games can be **derived exactly** from deck combinatorics and rules (the agent "knows the rules"), or **learned** from experience starting from flat Dirichlet priors (agent learns the game). Both modes must be supported and benchmarked; the derived mode should converge to Bayes-optimal play, which is a correctness test.

### 9.3 State-space engineering

Raw information states are too large (Hold'em infosets ~10^14+ even in limit [39, 47]). GNN agents must operate on **abstractions** declared in the GNN file:

- Blackjack: player total × soft flag (≈ 35) × dealer upcard (10) × count bucket (≈ 5–7). Tractable exactly.
- Kuhn: own card (3) × opponent card (3, hidden) × betting history (≤ 5). Fully tractable.
- Leduc: own card (3) × opp card (3) × board (4 incl. none) × history. Tractable.
- Limit Hold'em: hand-strength buckets (E[HS], E[HS²] or potential-aware clustering [47]) × opponent-range bucket × street × betting history abstraction.
- Trick-taking: hidden factor = card-location assignment abstracted to per-suit void/length beliefs.
- Hanabi: per-card (color, rank) belief factors, shared hint tokens; theory-of-mind factors for partner beliefs [31].

Multi-factor GNN state spaces with conditional independence (mean-field) keep A tensors manageable; report tensor sizes in run metadata.

### 9.4 Rendering targets

- `numpy-native` (new, small, Numba-jittable, batched over many tables) for throughput.
- `pymdp` for reference correctness [4].
- `JAX` (vmap over tables/seeds) for batched EFE evaluation [120].
- `RxInfer.jl` / `ActiveInference.jl` for model fitting to human data [5, 6].

Cross-backend equivalence test: same GNN, same observations, posteriors and EFE within 1e-6 (float64).

---

## 10. Active inference math for card games

### 10.1 Generative model

For focal player with hidden factors \(s_t\), observations \(o_t\), policies \(\pi\):

\[
P(o_{1:T}, s_{1:T}, \pi) = P(\pi)\,P(s_1)\prod_{t=2}^{T}P(s_t\mid s_{t-1},\pi)\prod_{t=1}^{T}P(o_t\mid s_t)
\]

with \(A = P(o\mid s)\), \(B = P(s'\mid s,u)\), \(C = \ln \tilde P(o)\), \(D = P(s_1)\), \(E = P(\pi)\) (as in the [GNN generative models doc](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/docs/active_inference/generative_models.md)).

### 10.2 Expected free energy

\[
G(\pi) = \sum_\tau \underbrace{D_{KL}\big[Q(o_\tau\mid\pi)\,\|\,\tilde P(o_\tau)\big]}_{\text{risk}} + \underbrace{\mathbb{E}_{Q(s_\tau\mid\pi)}\big[H[P(o_\tau\mid s_\tau)]\big]}_{\text{ambiguity}}
\]

\(Q(\pi) = \sigma(\ln E - \gamma G(\pi))\) [7, 8, 12].

### 10.3 Mapping payoffs to preferences

Card games give scalar payoffs \(r\). Required mapping options (declared in GNN):
- `logpref`: \(C(o) = \beta\, r(o)\) (Boltzmann preference; β is a free parameter, sweep it).
- `distributional`: \(\tilde P(o)\propto \exp(\beta r(o))\) over outcome observations.
- `risk-sensitive`: β < 0 vs β > 0 relates to risk-seeking/averse behavior; report the expected-utility-vs-EFE relationship (pragmatic EFE with log-preferences ≈ KL control) [13].

Fairness note: an AIF agent with pragmatic-only EFE and correct A/B is a Bayes decision maker; differences vs. basic strategy should vanish as β → ∞ in single-player blackjack. This is a mandatory sanity test.

### 10.4 Where epistemic value matters in card games

- Opponent modeling (which type is the opponent? tight/loose; bluff frequency) [36].
- Probing actions (bets that elicit information) in poker.
- Hanabi hint economy and partner modeling [31].
- Card-location inference in trick-taking (leading suits to discover voids).
- Count-dependent play in blackjack has no epistemic action (observations are not controlled), so epistemic terms should be ≈ 0; another sanity test.

### 10.5 Belief updates over deck composition

Exact posterior over remaining-deck counts \(n\) after observing removals is deterministic (counts are known if all cards are visible). When some cards are hidden (hole cards, burns), the posterior is multivariate hypergeometric. For abstraction factors (count buckets), A/B are computed by marginalizing exact combinatorics; supply a utility `derive_A_B(game, abstraction)` that enumerates or Monte-Carlo-estimates them with error bars.

### 10.6 Multi-agent

Each AIF agent models others as part of the environment (B includes opponent policies). Options: fixed opponent model, Dirichlet-learned opponent model, or recursive (k-level) theory of mind [18, 19]. Equilibrium play is not guaranteed; report exploitability vs. CFR equilibrium in Kuhn/Leduc.

---

## 11. Classical Monte Carlo validation suite (golden results)

All engine changes must pass this suite. Each test specifies: exact value (if known), Monte Carlo sample size, and an acceptance test (two-sided z/χ² at α = 0.001 with Bonferroni across the suite, or exact enumeration match).

### 11.1 Five-card poker hand frequencies (exact, enumeration)

Out of \(\binom{52}{5} = 2{,}598{,}960\) hands (computed for this document):

| Class | Count |
|---|---|
| Straight flush (incl. royal) | 40 |
| Four of a kind | 624 |
| Full house | 3,744 |
| Flush (excl. SF) | 5,108 |
| Straight (excl. SF) | 10,200 |
| Three of a kind | 54,912 |
| Two pair | 123,552 |
| One pair | 1,098,240 |
| High card | 1,302,540 |

Test: full enumeration equals table; MC with 10^8 deals passes χ².

### 11.2 Seven-card (Hold'em) hand-class frequencies

Enumerate all \(\binom{52}{7} = 133{,}784{,}560\) seven-card sets, best-5 class counts; compare with standard published tables (e.g., Wikipedia "Poker probability", cross-checked by our own enumeration). Also 1,326 starting combos / 169 strategic classes.

### 11.3 Hold'em preflop equities

All 169 hands vs. random hand and selected matchups (AA vs KK ≈ 81–82%, AKs vs QQ ≈ coin-flip-ish), exact by enumerating \(\binom{48}{5}\) boards; compare with an established evaluator (PokerKit [30] or OpenSpiel). Exact match required.

### 11.4 Blackjack

- Exact infinite-deck and finite-deck dealer final-total distributions given upcard (DP), compared to Griffin [66].
- Basic strategy house edge for specified rules (e.g., 6D, S17, DAS, LS, 3:2): published values are near −0.3% to −0.5% depending on rules; compute with a combinatorial analyzer and verify MC within CI with ≥10^9 rounds. Report our exact computed value as the golden number rather than any single published figure.
- Card counting: Hi-Lo true-count vs. player advantage slope (published ≈ +0.5% per true count) [66, 67, 68]; verify sign and approximate slope.
- Thorp's ten-count favorable situations [64].

### 11.5 Baccarat

Exact enumeration (8-deck): banker bet edge ≈ 1.06%, player ≈ 1.24%, tie (8:1) ≈ 14.4% [70, 71]. Exact match to 4 decimals by enumeration.

### 11.6 War

Distribution of game length and probability of non-termination under deterministic pickup order; reproduce published simulation findings [95]. This is the canonical throughput benchmark.

### 11.7 Shuffling

- Uniform shuffle: all 4! permutations of 4 cards uniform (χ², 10^7 trials); position-of-card uniformity for 52.
- GSR riffle: total variation distance vs. k matching Bayer–Diaconis closed form (sharp drop near k ≈ 7) [99].
- Rising-sequence statistic distribution [99, 102].

### 11.8 Klondike Solitaire

Reproduce solver-based win-rate estimates for thoughtful (known-card) Klondike and heuristic play from [88, 89] as a stretch validation.

### 11.9 Kuhn and Leduc equilibria

- Kuhn: game value for player 1 = −1/18 at equilibrium [35]; CFR converges to exploitability < 1e-4.
- Leduc: CFR+ exploitability curve consistent with OpenSpiel [20].

### 11.10 Birthday/matching problems as RNG sanity

Probability that a shuffled deck has no card in original position → 1/e (derangements); "same card twice in two decks" matching; first-ace position distribution. Cheap and powerful RNG checks.

---

## 12. Benchmarking protocol

### 12.1 Fairness rules

F1. Common random numbers: compared agents face identical deck orders (seeded per deal). Use eager shuffle.
F2. Duplicate format: for k-player games, each deal is replayed with all seat permutations (2 for heads-up, 6 for 3-handed rotation; for 6-max use cyclic rotations), as in duplicate poker/bridge [50, 57].
F3. Compute budgets: declared per decision (wall-clock and/or node expansions/FLOP proxy); harness enforces timeouts; report with and without equalized budgets.
F4. Information parity: agents only get their observation projection; harness asserts no access to hidden state (test with "leak canaries").
F5. Training budgets: learned agents report training samples; AIF learning agents report the same experience count.
F6. Pre-registration: hypotheses, primary metrics, sample sizes in a config committed before runs.

### 12.2 Metrics

- Single-player vs. house: EV per unit bet, SD, risk of ruin, N0 (hands to overcome 1 SD) [68].
- Two-player zero-sum: mbb/hand (milli-big-blinds per hand) with 95% CI; exploitability (exact for Kuhn/Leduc; local best response for larger [53]).
- Multi-player: per-seat payoff, α-Rank [116], Nash averaging [117], TrueSkill/Elo for populations [114, 115].
- Cooperative (Hanabi): mean score /25, perfect-game rate [31].
- Cognitive/AIF-specific: posterior calibration (Brier/log score of beliefs about hidden cards vs. truth), information gain realized, policy entropy, free-energy traces, decision latency.
- Throughput: hands/sec, decisions/sec, CPU-seconds per 10^6 hands, parallel efficiency.

### 12.3 Variance reduction

Duplicate + CRN; control variates using known EVs (e.g., all-in luck adjustment); AIVAT for poker [56]; antithetic deck orders (reverse permutation) where valid. Report raw and variance-reduced estimates.

### 12.4 Statistics

Paired comparisons via paired t / bootstrap over deals (block bootstrap over duplicate groups); multiple comparison correction (Holm); sequential testing (SPRT [113]) for early stopping; report effect sizes and CIs, never only p-values. Seeds: ≥ 5 independent training seeds for learned/learning agents.

---

## 13. Throughput and parallelism (CPU first)

### 13.1 Execution tiers

| Tier | Mechanism | Use |
|---|---|---|
| T0 scalar reference | pure Python, readable | correctness oracle |
| T1 vectorized | NumPy over batch of B tables (struct-of-arrays state) [118] | simple games, validation MC |
| T2 JIT | Numba `@njit(parallel=True)` kernels for shuffle, deal, evaluate, settle [119] | hot loops |
| T3 multi-process | `concurrent.futures.ProcessPoolExecutor` / Ray workers, each running T1/T2 batches [28] | multi-core scaling |
| T4 optional | JAX `vmap`/`pmap`, Pgx-style functional envs [26, 120] | batched AIF math, GPU if present |
| T5 optional | Rust/C++ core via PyO3 (EnvPool-style batching [27]) | if Numba insufficient |

### 13.2 Design rules for speed

- Struct-of-arrays state with fixed-size buffers; no per-card Python objects in hot paths.
- Hand evaluators: 7-card lookup (perfect hash) in Numba.
- Batched agents: `batch_act` on B observations; AIF agents batch posterior updates as tensor contractions (einsum over factors) and cache EFE per (belief bucket) when beliefs are discrete-bucketed.
- Embarrassingly parallel decomposition by deal-seed ranges; each worker gets a SeedSequence child [108]; results reduced with Welford/Chan parallel variance merging.
- Avoid GIL contention: processes, not threads, unless in Numba nogil regions.
- Report Amdahl-style scaling curves (1, 2, 4, …, all cores) [122].

### 13.3 Targets (to be measured, not promised)

- War, Blackjack basic strategy, Baccarat: aim ≥ 10^6 hands/sec/node at T2+T3.
- Hold'em equity enumeration: full 169×169 table in minutes on 32 cores.
- AIF blackjack (derived A/B, cached policies): near-basic-strategy throughput; AIF with online inference: ≥ 10^4 decisions/sec batched.

---

## 14. Randomness, reproducibility, provenance

- Root seed → `SeedSequence` tree: `root / experiment / matchup / deal_block / deal_id` [108]. Deal order depends only on (root, deal_id), never on agent behavior (CRN).
- Agent RNG streams are separate children (agent randomness does not perturb deck).
- Generator: PCG64DXSM or Philox [105, 106]; record bit generator name and version.
- Run manifest: git hash, package versions, CPU model, config, seeds, GNN file hashes (the GNN pipeline already supports validation/type-checking steps to include).
- Event logs in compact binary (Arrow/Parquet) with replay tool; any reported result can be re-derived.
- RNG quality: run selected TestU01 SmallCrush/Crush batteries [109] on the deal stream in CI nightly (optional), plus Section 11.7 and 11.10 tests always.

---

## 15. Game catalog and milestones

### 15.1 Catalog (priority order)

| P | Game | Deck | Info | Players | Why |
|---|---|---|---|---|---|
| 0 | War | 52 | perfect (no decisions) | 2 | throughput, engine |
| 0 | Kuhn poker | 3 | imperfect | 2 | exact equilibrium, AIF clarity |
| 0 | Leduc Hold'em | 6 | imperfect | 2 | standard benchmark [36] |
| 0 | Blackjack | n×52 shoe | imperfect (hole card) | 1 vs house | classical results [63–68] |
| 1 | Baccarat | 8×52 | none (fixed rules) | — | exact validation |
| 1 | Limit / No-limit Hold'em | 52 | imperfect | 2–6 | flagship |
| 1 | Five-card draw | 52 | imperfect | 2–6 | draw operations |
| 1 | Crazy Eights / UNO | 52 / 108 | imperfect | 2–4 | shedding games [22] |
| 2 | Hearts, Spades | 52 | imperfect | 4 | trick-taking, PIMC |
| 2 | Gin Rummy | 52 | imperfect | 2 | EAAI challenge [91] |
| 2 | Hanabi | 50 | cooperative imperfect | 2–5 | epistemic/ToM [31] |
| 2 | Klondike | 52 | hidden tableau | 1 | solvability [88, 89] |
| 3 | Skat, Euchre, Bridge (card play) | 32/24/52 | imperfect | 3–4 | PIMC literature [75, 79] |
| 3 | Cribbage, Tarot, Dou Dizhu | 52/78/54 | imperfect | 2–4 | variety [85] |

### 15.2 Milestones

- M0 (weeks 1–2): L0–L2, French52 + custom decks, ops, logs, shuffle tests (11.7, 11.10).
- M1 (weeks 3–4): orchestrator + War, Kuhn, Leduc, Blackjack, Baccarat; golden suite 11.1, 11.4, 11.5, 11.6, 11.9.
- M2 (weeks 5–7): GNN binding + renderer (numpy-native, pymdp); AIF Kuhn/Leduc/Blackjack; derived A/B; sanity tests in 10.3–10.4.
- M3 (weeks 8–10): benchmark harness (CRN, duplicate, budgets, stats, reports); strategy zoo baselines; OpenSpiel/RLCard adapters.
- M4 (weeks 11–14): parallel tiers T2–T3, throughput report; Hold'em limit with abstractions; seven-card and equity tests.
- M5 (weeks 15+): Hanabi, trick-taking, UNO, learning AIF (A/B Dirichlet), sophisticated inference, human-data fitting via ActiveInference.jl.

---

## 16. Testing strategy

- Unit: every op, encoding round-trip, visibility projection.
- Property-based (Hypothesis): card conservation (multiset invariant across all zones), no duplicated instances, legal-action non-emptiness unless terminal, replay(log) == state.
- Statistical: Section 11 with fixed seeds in CI (fast subset) and full nightly.
- Cross-implementation: our Kuhn/Leduc/Hold'em vs. OpenSpiel and RLCard trajectories under identical deals; payoffs identical.
- AIF: cross-backend equality; Bayes-optimal convergence in blackjack; zero-epistemic sanity; Kuhn exploitability report.
- Leak canaries: inject a hidden marker into hidden state; fail if it appears in any agent observation.
- Performance regression: benchmark per commit on fixed hardware profile.

---

## 17. Repository layout and coding standards

```
gnn_cards/
  core/        rng.py deck.py encodings.py zones.py ops.py log.py visibility.py
  engine/      orchestrator.py phases.py legal.py scoring.py
  games/       war/ kuhn/ leduc/ blackjack/ baccarat/ holdem/ draw5/ uno/ hearts/ hanabi/ klondike/
               (each: game.yaml, hooks.py, README.md, tests/)
  decks/       french52.yaml joker54.yaml piquet32.yaml euchre24.yaml tarot78.yaml uno108.yaml hanabi50.yaml
  eval/        evaluators (5/7-card), equity, blackjack_exact.py, baccarat_exact.py
  agents/      random.py rules/ counting/ cfr/ mccfr/ pimc.py ismcts.py adapters/{openspiel,rlcard,pettingzoo}
  aif/         gnn_binding.py derive_ab.py render_numpy.py render_pymdp.py render_jax.py
  gnn/         *.md GNN agent files (Appendix A)
  bench/       harness.py crn.py duplicate.py budgets.py stats.py report.py
  parallel/    pool.py numba_kernels.py ray_backend.py
  validation/  golden/*.json test_golden.py
  docs/
```

Standards: Python ≥ 3.11, type hints, `uv` environment (matching GNN repo practice), ruff + mypy strict in core, NumPy-style docstrings, every public function has a test, AGENTS.md per module (GNN convention).

---

## 18. Risks and open questions

- State-space explosion for AIF in large games: mitigate with abstractions, factorization, amortized (deep) AIF, and tree search; be explicit that AIF in NLHE will be a cognitive-model study, not a solver competitor.
- Fairness of compute: AIF policy enumeration cost grows with horizon; equalize budgets or report Pareto (performance vs. compute).
- Preference mapping (β) can dominate results; always sweep and report.
- Multi-agent non-stationarity when multiple AIF learners interact.
- GNN spec drift: lock to a GNN version and pin repo commit in manifests.
- Licensing: OpenSpiel (Apache-2.0), RLCard (MIT), pymdp (MIT); verify before vendoring any code.
- Open question: should card-game binding become an official GNN extension? Propose via GNN repo issue after M2.

---

## 19. Full bibliography

Notes: entries 1, 2, 4, 5, 17, 20, 22, 23 were checked against their sources while preparing this document. All other entries come from the standard literature and should be checked again (author lists, pages, DOIs) before being used in a publication. DOIs are only given where we are confident of them.

### Active inference and GNN
1. Smékal, J., & Friedman, D. A. (2023). Generalized Notation Notation for Active Inference Models. Active Inference Journal / Active Inference Institute. Zenodo. https://doi.org/10.5281/zenodo.7803328 (full text: https://danielarifriedman.com/papers/2023_GNN/full_text.md)
2. Friedman, D. A. (2026). Generalized Notation Notation (GNN) [software]. Active Inference Institute. https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation ; Zenodo record https://zenodo.org/records/23631909
3. Active Inference Institute. GNN project page. https://activeinference.institute/projects/gnn/
4. Heins, C., Millidge, B., Demekas, D., Klein, B., Friston, K., Couzin, I. D., & Tschantz, A. (2022). pymdp: A Python library for active inference in discrete state spaces. Journal of Open Source Software, 7(73), 4098. https://doi.org/10.21105/joss.04098
5. Nehrer, S. W., Ehrenreich Laursen, J., Heins, C., Friston, K., Mathys, C., & Waade, P. T. (2025). Introducing ActiveInference.jl: A Julia library for simulation and parameter estimation with active inference models. Entropy. https://pure.au.dk/portal/en/publications/introducing-activeinferencejl-a-julia-library-for-simulation-and-/
6. Bagaev, D., Podusenko, A., & de Vries, B. (2023). RxInfer: A Julia package for reactive real-time Bayesian inference. Journal of Open Source Software, 8(84), 5161. https://doi.org/10.21105/joss.05161
7. Friston, K., FitzGerald, T., Rigoli, F., Schwartenbeck, P., & Pezzulo, G. (2017). Active inference: A process theory. Neural Computation, 29(1), 1–49. https://doi.org/10.1162/NECO_a_00912
8. Da Costa, L., Parr, T., Sajid, N., Veselic, S., Neacsu, V., & Friston, K. (2020). Active inference on discrete state-spaces: A synthesis. Journal of Mathematical Psychology, 99, 102447. https://doi.org/10.1016/j.jmp.2020.102447
9. Smith, R., Friston, K. J., & Whyte, C. J. (2022). A step-by-step tutorial on active inference and its application to empirical data. Journal of Mathematical Psychology, 107, 102632. https://doi.org/10.1016/j.jmp.2021.102632
10. Parr, T., Pezzulo, G., & Friston, K. J. (2022). Active Inference: The Free Energy Principle in Mind, Brain, and Behavior. MIT Press. https://doi.org/10.7551/mitpress/12441.001.0001
11. Friston, K., Da Costa, L., Hafner, D., Hesp, C., & Parr, T. (2021). Sophisticated inference. Neural Computation, 33(3), 713–763. https://doi.org/10.1162/neco_a_01351
12. Friston, K., Rigoli, F., Ognibene, D., Mathys, C., Fitzgerald, T., & Pezzulo, G. (2015). Active inference and epistemic value. Cognitive Neuroscience, 6(4), 187–214. https://doi.org/10.1080/17588928.2015.1020053
13. Millidge, B., Tschantz, A., & Buckley, C. L. (2021). Whence the expected free energy? Neural Computation, 33(2), 447–482. https://doi.org/10.1162/neco_a_01354
14. Champion, T., Da Costa, L., Bowman, H., & Grześ, M. (2022). Branching time active inference: The theory and its generality. Neural Networks, 151, 295–316.
15. Fountas, Z., Sajid, N., Mediano, P. A. M., & Friston, K. (2020). Deep active inference agents using Monte-Carlo methods. NeurIPS 33. arXiv:2006.04176.
16. Tschantz, A., Millidge, B., Seth, A. K., & Buckley, C. L. (2020). Reinforcement learning through active inference. arXiv:2002.12636.
17. Demekas, D., Heins, C., & Klein, B. (2023). An analytical model of active inference in the Iterated Prisoner's Dilemma. arXiv:2306.15494. https://arxiv.org/abs/2306.15494
18. Friston, K., & Frith, C. (2015). A duet for one. Consciousness and Cognition, 36, 390–405.
19. Pöppel, J., Kahl, S., & Kopp, S. (2022). Resonating minds: Emergent collaboration through hierarchical active inference. Cognitive Computation, 14, 581–601.

### Frameworks
20. Lanctot, M., Lockhart, E., Lespiau, J.-B., Zambaldi, V., Upadhyay, S., Pérolat, J., et al. (2019). OpenSpiel: A framework for reinforcement learning in games. arXiv:1908.09453. https://arxiv.org/abs/1908.09453
21. Walton, M., & Lisy, V. (2021). Multi-agent reinforcement learning in OpenSpiel: A reproduction report. arXiv:2103.00187. https://arxiv.org/abs/2103.00187
22. Zha, D., Lai, K.-H., Cao, Y., Huang, S., Wei, R., Guo, J., & Hu, X. (2019). RLCard: A toolkit for reinforcement learning in card games. arXiv:1910.04376. https://arxiv.org/abs/1910.04376
23. Zha, D., Lai, K.-H., Huang, S., Cao, Y., Reddy, K., Vargas, J., Nguyen, A., Wei, R., Guo, J., & Hu, X. (2020). RLCard: A platform for reinforcement learning in card games. Proc. IJCAI-20 (Demos), 5264–5266. https://doi.org/10.24963/ijcai.2020/764
24. Terry, J. K., Black, B., Grammel, N., et al. (2021). PettingZoo: Gym for multi-agent reinforcement learning. NeurIPS 34. arXiv:2009.14471.
25. Towers, M., Kwiatkowski, A., Terry, J., et al. (2024). Gymnasium: A standard interface for reinforcement learning environments. arXiv:2407.17032.
26. Koyamada, S., Okano, S., Nishimori, S., et al. (2023). Pgx: Hardware-accelerated parallel game simulators for reinforcement learning. NeurIPS 36 (Datasets and Benchmarks). arXiv:2303.17503.
27. Weng, J., Lin, M., Huang, S., et al. (2022). EnvPool: A highly parallel reinforcement learning environment execution engine. NeurIPS 35 (Datasets and Benchmarks). arXiv:2206.10558.
28. Moritz, P., Nishihara, R., Wang, S., et al. (2018). Ray: A distributed framework for emerging AI applications. OSDI '18, 561–577.
29. Liang, E., Liaw, R., Nishihara, R., et al. (2018). RLlib: Abstractions for distributed reinforcement learning. ICML 2018.
30. Kim, J. (2023). PokerKit: A comprehensive Python library for fine-grained multi-variant poker game simulations. IEEE Transactions on Games. arXiv:2308.07327.
31. Bard, N., Foerster, J. N., Chandar, S., et al. (2020). The Hanabi challenge: A new frontier for AI research. Artificial Intelligence, 280, 103216. https://doi.org/10.1016/j.artint.2019.103216
32. Piette, É., Soemers, D. J. N. J., Stephenson, M., Sironi, C. F., Winands, M. H. M., & Browne, C. (2020). Ludii – The Ludemic General Game System. ECAI 2020.
33. Genesereth, M., Love, N., & Pell, B. (2005). General game playing: Overview of the AAAI competition. AI Magazine, 26(2), 62–72.
34. Thielscher, M. (2010). A general game description language for incomplete information games. AAAI 2010.

### Poker and imperfect-information games
35. Kuhn, H. W. (1950). A simplified two-person poker. In Contributions to the Theory of Games I (Annals of Mathematics Studies 24), 97–103. Princeton University Press.
36. Southey, F., Bowling, M., Larson, B., Piccione, C., Burch, N., Billings, D., & Rayner, C. (2005). Bayes' bluff: Opponent modelling in poker. UAI 2005, 550–558.
37. Zinkevich, M., Johanson, M., Bowling, M., & Piccione, C. (2007). Regret minimization in games with incomplete information. NeurIPS 20.
38. Lanctot, M., Waugh, K., Zinkevich, M., & Bowling, M. (2009). Monte Carlo sampling for regret minimization in extensive games. NeurIPS 22, 1078–1086.
39. Bowling, M., Burch, N., Johanson, M., & Tammelin, O. (2015). Heads-up limit hold'em poker is solved. Science, 347(6218), 145–149. https://doi.org/10.1126/science.1259433
40. Tammelin, O. (2014). Solving large imperfect information games using CFR+. arXiv:1407.5042.
41. Brown, N., & Sandholm, T. (2019). Solving imperfect-information games via discounted regret minimization. AAAI 2019.
42. Brown, N., Lerer, A., Gross, S., & Sandholm, T. (2019). Deep counterfactual regret minimization. ICML 2019.
43. Steinberger, E., Lerer, A., & Brown, N. (2020). DREAM: Deep regret minimization with advantage baselines and model-free learning. arXiv:2006.10410.
44. Heinrich, J., & Silver, D. (2016). Deep reinforcement learning from self-play in imperfect-information games. arXiv:1603.01121.
45. Heinrich, J., Lanctot, M., & Silver, D. (2015). Fictitious self-play in extensive-form games. ICML 2015.
46. Lanctot, M., Zambaldi, V., Gruslys, A., et al. (2017). A unified game-theoretic approach to multiagent reinforcement learning. NeurIPS 30. arXiv:1711.00832.
47. Johanson, M. (2013). Measuring the size of large no-limit poker games. arXiv:1302.7008. See also Johanson, M., Burch, N., Valenzano, R., & Bowling, M. (2013). Evaluating state-space abstractions in extensive-form games. AAMAS 2013.
48. Moravčík, M., Schmid, M., Burch, N., et al. (2017). DeepStack: Expert-level artificial intelligence in heads-up no-limit poker. Science, 356(6337), 508–513. https://doi.org/10.1126/science.aam6960
49. Brown, N., & Sandholm, T. (2018). Superhuman AI for heads-up no-limit poker: Libratus beats top professionals. Science, 359(6374), 418–424. https://doi.org/10.1126/science.aao1733
50. Brown, N., & Sandholm, T. (2019). Superhuman AI for multiplayer poker. Science, 365(6456), 885–890. https://doi.org/10.1126/science.aay2400
51. Brown, N., Bakhtin, A., Lerer, A., & Gong, Q. (2020). Combining deep reinforcement learning and search for imperfect-information games (ReBeL). NeurIPS 33. arXiv:2007.13544.
52. Schmid, M., Moravčík, M., Burch, N., et al. (2023). Student of Games: A unified learning algorithm for both perfect and imperfect information games. Science Advances, 9(46), eadg3256. https://doi.org/10.1126/sciadv.adg3256
53. Lisý, V., & Bowling, M. (2017). Equilibrium approximation quality of current no-limit poker bots. AAAI Workshop on Computer Poker and Imperfect Information Games. arXiv:1612.07547.
54. Zinkevich, M., Bowling, M., Bard, N., Kan, M., & Billings, D. (2006). Optimal unbiased estimators for evaluating agent performance. AAAI 2006.
55. White, M., & Bowling, M. (2009). Learning a value analysis tool for agent evaluation. IJCAI 2009.
56. Burch, N., Schmid, M., Moravčík, M., Morrill, D., & Bowling, M. (2018). AIVAT: A new variance reduction technique for agent evaluation in imperfect information games. AAAI 2018. arXiv:1612.06915.
57. Bard, N., Hawkin, J., Rubin, J., & Zinkevich, M. (2013). The Annual Computer Poker Competition. AI Magazine, 34(2), 112.
58. Billings, D., Davidson, A., Schaeffer, J., & Szafron, D. (2002). The challenge of poker. Artificial Intelligence, 134(1–2), 201–240.
59. Rubin, J., & Watson, I. (2011). Computer poker: A review. Artificial Intelligence, 175(5–6), 958–987.
60. Chen, B., & Ankenman, J. (2006). The Mathematics of Poker. ConJelCo.
61. von Neumann, J., & Morgenstern, O. (1944). Theory of Games and Economic Behavior. Princeton University Press.
62. Suffecool, K. ("Cactus Kev"). Poker hand evaluator (web article/software, c. 2000s); and the "Two Plus Two" 7-card lookup evaluator (community software). Cite as software with access date.

### Blackjack, baccarat, gambling mathematics
63. Baldwin, R. R., Cantey, W. E., Maisel, H., & McDermott, J. P. (1956). The optimum strategy in blackjack. Journal of the American Statistical Association, 51(275), 429–439. https://doi.org/10.1080/01621459.1956.10501334
64. Thorp, E. O. (1962). Beat the Dealer: A Winning Strategy for the Game of Twenty-One. Blaisdell (rev. ed. Random House, 1966).
65. Thorp, E. O. (1961). A favorable strategy for twenty-one. Proceedings of the National Academy of Sciences, 47(1), 110–112. https://doi.org/10.1073/pnas.47.1.110
66. Griffin, P. A. (1979/1999). The Theory of Blackjack (6th ed.). Huntington Press.
67. Wong, S. (1994). Professional Blackjack. Pi Yee Press.
68. Schlesinger, D. (2005). Blackjack Attack: Playing the Pros' Way (3rd ed.). RGE Publishing.
69. Epstein, R. A. (2009). The Theory of Gambling and Statistical Logic (2nd ed.). Academic Press.
70. Ethier, S. N. (2010). The Doctrine of Chances: Probabilistic Aspects of Gambling. Springer. https://doi.org/10.1007/978-3-540-78783-9
71. Thorp, E. O., & Walden, W. E. (1966). A favorable side bet in Nevada baccarat. Journal of the American Statistical Association, 61(314), 313–328.
72. Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction (2nd ed.). MIT Press. (Blackjack Monte Carlo ES example, Ch. 5.)

### Search under imperfect information
73. Frank, I., & Basin, D. (1998). Search in games with incomplete information: A case study using Bridge card play. Artificial Intelligence, 100(1–2), 87–123.
74. Long, J. R., Sturtevant, N. R., Buro, M., & Furtak, T. (2010). Understanding the success of perfect information Monte Carlo sampling in game tree search. AAAI 2010.
75. Ginsberg, M. L. (2001). GIB: Imperfect information in a computationally challenging game. Journal of Artificial Intelligence Research, 14, 303–358.
76. Cowling, P. I., Powley, E. J., & Whitehouse, D. (2012). Information set Monte Carlo tree search. IEEE Transactions on Computational Intelligence and AI in Games, 4(2), 120–143.
77. Browne, C. B., Powley, E., Whitehouse, D., et al. (2012). A survey of Monte Carlo tree search methods. IEEE TCIAIG, 4(1), 1–43.
78. Kocsis, L., & Szepesvári, C. (2006). Bandit based Monte-Carlo planning. ECML 2006, LNCS 4212, 282–293.
79. Buro, M., Long, J. R., Furtak, T., & Sturtevant, N. (2009). Improving state evaluation, inference, and search in trick-based card games. IJCAI 2009.
80. Furtak, T., & Buro, M. (2013). Recursive Monte Carlo search for imperfect information games. IEEE CIG 2013.

### Other card games
81. Yeh, C.-K., Hsieh, C.-Y., & Lin, H.-T. (2018). Automatic bridge bidding using deep reinforcement learning. IEEE Transactions on Games, 10(4), 365–377.
82. Hu, H., & Foerster, J. N. (2020). Simplified action decoder for deep multi-agent reinforcement learning. ICLR 2020.
83. Hu, H., Lerer, A., Peysakhovich, A., & Foerster, J. (2020). "Other-Play" for zero-shot coordination. ICML 2020.
84. Lerer, A., Hu, H., Foerster, J., & Brown, N. (2020). Improving policies via search in cooperative partially observable games. AAAI 2020.
85. Zha, D., Xie, J., Ma, W., Zhang, S., Lian, X., Hu, X., & Liu, J. (2021). DouZero: Mastering DouDizhu with self-play deep reinforcement learning. ICML 2021.
86. Jiang, Q., Li, K., Du, B., Chen, H., & Fang, H. (2019). DeltaDou: Expert-level Doudizhu AI through self-play. IJCAI 2019.
87. Li, J., Koyamada, S., Ye, Q., et al. (2020). Suphx: Mastering Mahjong with deep reinforcement learning. arXiv:2003.13590.
88. Yan, X., Diaconis, P., Rusmevichientong, P., & Van Roy, B. (2005). Solitaire: Man versus machine. NeurIPS 17.
89. Blake, C., & Gent, I. P. (2019). The winnability of Klondike Solitaire and many other patience games. arXiv:1906.12314.
90. Sturtevant, N. R., & White, A. M. (2006). Feature construction for reinforcement learning in Hearts. Computers and Games 2006.
91. Neller, T. W., et al. (2021). EAAI-21 undergraduate research challenge: Gin Rummy. AAAI Symposium on Educational Advances in AI.
92. Ward, C. D., & Cowling, P. I. (2009). Monte Carlo search applied to card selection in Magic: The Gathering. IEEE CIG 2009.
93. Churchill, A., Biderman, S., & Herrick, A. (2019). Magic: The Gathering is Turing complete. arXiv:1904.09828.
94. Dockhorn, A., & Mostaghim, S. (2019). Introducing the Hearthstone-AI competition. arXiv:1906.04238.
95. Ben-Naim, E., & Krapivsky, P. L. (2010). Parity and ruin in a stochastic game (the card game War). European Physical Journal B, 25, 239–243. (Verify; alternative: Lakshtanov, E., & Roshchina, V. (2010). On finiteness in the card game of war. arXiv:1007.1371.)

### Shuffling and randomness
96. Fisher, R. A., & Yates, F. (1938). Statistical Tables for Biological, Agricultural and Medical Research. Oliver & Boyd.
97. Durstenfeld, R. (1964). Algorithm 235: Random permutation. Communications of the ACM, 7(7), 420. https://doi.org/10.1145/364520.364540
98. Knuth, D. E. (1997). The Art of Computer Programming, Vol. 2: Seminumerical Algorithms (3rd ed.). Addison-Wesley.
99. Bayer, D., & Diaconis, P. (1992). Trailing the dovetail shuffle to its lair. Annals of Applied Probability, 2(2), 294–313. https://doi.org/10.1214/aoap/1177005705
100. Aldous, D., & Diaconis, P. (1986). Shuffling cards and stopping times. American Mathematical Monthly, 93(5), 333–348.
101. Gilbert, E. N. (1955). Theory of shuffling. Bell Labs Technical Memorandum; Reeds, J. (1981), unpublished manuscript. (GSR model.)
102. Trefethen, L. N., & Trefethen, L. M. (2000). How many shuffles to randomize a deck of cards? Proceedings of the Royal Society A, 456(2002), 2561–2568.
103. Diaconis, P., Fulman, J., & Holmes, S. (2013). Analysis of casino shelf shuffling machines. Annals of Applied Probability, 23(4), 1692–1720.
104. Matsumoto, M., & Nishimura, T. (1998). Mersenne Twister. ACM TOMACS, 8(1), 3–30.
105. O'Neill, M. E. (2014). PCG: A family of simple fast space-efficient statistically good algorithms for random number generation. Harvey Mudd College Technical Report HMC-CS-2014-0905.
106. Salmon, J. K., Moraes, M. A., Dror, R. O., & Shaw, D. E. (2011). Parallel random numbers: As easy as 1, 2, 3. SC '11. https://doi.org/10.1145/2063384.2063405
107. Steele, G. L., Lea, D., & Flood, C. H. (2014). Fast splittable pseudorandom number generators. OOPSLA 2014.
108. NumPy Developers. Random sampling: SeedSequence, Generator, PCG64DXSM, Philox. https://numpy.org/doc/stable/reference/random/
109. L'Ecuyer, P., & Simard, R. (2007). TestU01: A C library for empirical testing of random number generators. ACM TOMS, 33(4), 22.

### Monte Carlo, evaluation, ratings
110. Metropolis, N., & Ulam, S. (1949). The Monte Carlo method. JASA, 44(247), 335–341.
111. Owen, A. B. (2013). Monte Carlo Theory, Methods and Examples. https://artowen.su.domains/mc/
112. Glasserman, P. (2003). Monte Carlo Methods in Financial Engineering. Springer. (Common random numbers, control variates, antithetics.)
113. Wald, A. (1945). Sequential tests of statistical hypotheses. Annals of Mathematical Statistics, 16(2), 117–186.
114. Elo, A. E. (1978). The Rating of Chessplayers, Past and Present. Arco.
115. Herbrich, R., Minka, T., & Graepel, T. (2006). TrueSkill: A Bayesian skill rating system. NeurIPS 19.
116. Omidshafiei, S., Papadimitriou, C., Piliouras, G., et al. (2019). α-Rank: Multi-agent evaluation by evolution. Scientific Reports, 9, 9937.
117. Balduzzi, D., Tuyls, K., Perolat, J., & Graepel, T. (2018). Re-evaluating evaluation. NeurIPS 31.

### Computing
118. Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. Nature, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2
119. Lam, S. K., Pitrou, A., & Seibert, S. (2015). Numba: A LLVM-based Python JIT compiler. LLVM-HPC 2015. https://doi.org/10.1145/2833157.2833162
120. Bradbury, J., Frostig, R., Hawkins, P., et al. (2018). JAX: Composable transformations of Python+NumPy programs. http://github.com/google/jax
121. Rocklin, M. (2015). Dask: Parallel computation with blocked algorithms and task scheduling. SciPy 2015.
122. Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale computing capabilities. AFIPS Spring Joint Computer Conference, 483–485.
123. Romano Martinez, Y., et al. (2025). LLMs as agentic cooperative players in multiplayer UNO. arXiv:2509.09867. https://arxiv.org/abs/2509.09867

### Deep RL baselines
124. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. Nature, 518, 529–533.
125. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
126. Silver, D., Hubert, T., Schrittwieser, J., et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. Science, 362(6419), 1140–1144.

---

## Appendix A: Example GNN files

### A.1 Kuhn poker, player 1, active inference

```
# GNN Example: Kuhn Poker AIF Agent (Player 1)
# GNN Version: 1.0

## GNNSection
KuhnPokerAIF_P1

## GNNVersionAndFlags
GNN v1

## ModelName
Kuhn Poker Active Inference Agent (first to act)

## ModelAnnotation
Two hidden factors: own card (known after deal; kept as factor for generality)
and opponent card (hidden). Betting-history factor is controllable.
Observations: own card, opponent action, showdown outcome.
Preferences derived from chip payoffs with inverse temperature beta.

## StateSpaceBlock
s_f0[3,1,type=int]     # own card {J,Q,K}
s_f1[3,1,type=int]     # opponent card {J,Q,K}
s_f2[6,1,type=int]     # betting node {start, p1_check, p1_bet, p2_bet_after_check, terminal_fold, terminal_showdown}
o_m0[3,1,type=int]     # observed own card
o_m1[3,1,type=int]     # observed opponent action {none, check/fold, bet/call}
o_m2[5,1,type=int]     # outcome {ongoing, -2, -1, +1, +2}
u_c2[2,1,type=int]     # action {pass, bet}
A_m0[3,3,3,6,type=float]
A_m1[3,3,3,6,type=float]
A_m2[5,3,3,6,type=float]
B_f2[6,6,2,type=float]
C_m2[5,type=float]
D_f0[3,type=float]
D_f1[3,type=float]
D_f2[6,type=float]
G[pi,type=float]
t[1,type=int]

## Connections
D_f0-s_f0
D_f1-s_f1
D_f2-s_f2
s_f0-A_m0
s_f1-A_m2
s_f2-A_m1
s_f2-A_m2
A_m0-o_m0
A_m1-o_m1
A_m2-o_m2
s_f2-B_f2
u_c2-B_f2
C_m2>G
G>u_c2

## InitialParameterization
D_f0={(0.3333,0.3333,0.3333)}
D_f1={(0.3333,0.3333,0.3333)}   # renderer conditions on s_f0 (no replacement)
C_m2={(0.0,-2.0,-1.0,1.0,2.0)}  # multiplied by beta in renderer
# A_*, B_f2 derived by gnn_cards.aif.derive_ab(game="kuhn", seat=0, opponent_policy=...)

## Equations
Q(s) = sigma(ln D + ln A^T o)
G(pi) = sum_tau [ KL(Q(o|pi) || P(o)) + E_Q(s|pi)[H(A)] ]
Q(pi) = sigma(-gamma * G(pi))

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=3

## ActInfOntologyAnnotation
s_f1=HiddenState
s_f2=HiddenState
o_m1=Observation
o_m2=Observation
A_m2=LikelihoodMatrix
B_f2=TransitionMatrix
C_m2=LogPreferenceVector
D_f1=Prior
G=ExpectedFreeEnergy
u_c2=Action

## CardGameBinding
cards:game=kuhn
cards:deck=explicit(J,Q,K)
cards:focal_seat=0
cards:A_source=derived
cards:B_source=derived(opponent=learned_dirichlet(alpha=1.0))
cards:C_source=payoff_to_logpref(beta=1.0)

## Footer
KuhnPokerAIF_P1

## Signature
Prepared for gnn_cards v0.1
```

### A.2 Blackjack with count-aware beliefs (sketch)

Hidden factors: `s_f0[35]` player total×soft, `s_f1[10]` dealer hole-card class, `s_f2[6]` true-count bucket. Observations: player total, dealer upcard, visible cards (aggregated to count delta), outcome. Controls: hit/stand/double/split/surrender. A, B derived from shoe composition via multivariate hypergeometric; C from payoffs (blackjack 1.5, win 1, push 0, loss −1, double ±2). Sanity: β→∞ reproduces basic strategy at neutral count and known index deviations at high/low counts.

### A.3 Hanabi (sketch)

Per-hand-slot factors `s_slot_i[25]` (color×rank), partner belief factors for theory of mind, hint-token counter as observed state; epistemic value drives hint giving/receiving. Benchmark against SAD/Other-Play scores reported in [82, 83].

---

## Appendix B: Interface stubs (Python)

```python
# gnn_cards/core/deck.py
@dataclass(frozen=True)
class DeckSpec:
    name: str
    attributes: dict[str, tuple]          # attr -> domain
    cards: np.ndarray                      # (N, n_attr) int8 attribute codes
    multiplicity: np.ndarray               # (N,) copies per card type
    def instances(self) -> np.ndarray: ... # (M,) card-type id per physical card

# gnn_cards/core/ops.py
def shuffle(state: State, zone: ZoneId, method: str, rng: Generator) -> tuple[State, list[Event]]: ...
def move(state: State, src: ZoneId, dst: ZoneId, n: int = 1, *,
         where: str = "top", face: str = "down") -> tuple[State, list[Event]]: ...
def reveal(state: State, target: CardRef | ZoneId, to: Players) -> tuple[State, list[Event]]: ...

# gnn_cards/engine/orchestrator.py
class Orchestrator:
    def __init__(self, game: GameSpec, agents: list[Agent], seeds: SeedTree): ...
    def play_episode(self, deal_id: int) -> EpisodeResult: ...
    def play_batch(self, deal_ids: np.ndarray) -> BatchResult: ...   # vectorized path

# gnn_cards/aif/gnn_binding.py
def load_gnn_agent(path: str, game: GameSpec, backend: str = "numpy") -> Agent: ...
def derive_ab(game: GameSpec, seat: int, abstraction: Abstraction,
              opponent_policy: Policy | None, method: str = "exact" | "mc",
              n_samples: int = 10**6) -> tuple[list[np.ndarray], list[np.ndarray]]: ...

# gnn_cards/bench/harness.py
@dataclass
class MatchConfig:
    game: str; agents: list[str]; n_deals: int; duplicate: bool = True
    seat_rotation: bool = True; budget_ms: float | None = None; root_seed: int = 0
def run_match(cfg: MatchConfig, workers: int = os.cpu_count()) -> MatchReport: ...
```

---

## Appendix C: Glossary

- Information set: set of game histories indistinguishable to a player.
- CRN: common random numbers; identical randomness across compared conditions.
- Duplicate: replaying identical deals with seats swapped.
- Exploitability: how much a best response gains against a strategy (0 at Nash in 2p zero-sum).
- EFE: expected free energy, the policy-scoring functional in active inference.
- A/B/C/D/E: likelihood, transitions, log-preferences, initial state prior, policy prior.
- PIMC: Perfect Information Monte Carlo (determinization).
- mbb/hand: milli-big-blinds per hand.
- Penetration: fraction of a shoe dealt before reshuffle.
