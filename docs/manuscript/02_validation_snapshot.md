# What the validation establishes about rules and model calculations {#sec:validation-snapshot}

The validation suite asks whether known consequences of a particular game or deck can be
recovered before a policy comparison is interpreted. Its records use several routes. Exact
enumeration checks the declared chance and settlement rules. An independent solver checks
whether a rule implementation can reproduce the payoffs of a reference strategy. A
fixed-seed simulation checks a sampled quantity against a declared acceptance rule. The
routes have different error sources, so the acceptance check and any sampling uncertainty
are reported separately. The validation atlas [@fig:validation-atlas] brings together
examples from these routes.

The blackjack record uses a {{BLACKJACK_DECKS}}-deck shoe, a dealer who stands on all
seventeens, a natural payout of {{BLACKJACK_PAYS}} to one, and the committed basic-strategy
chart. Over {{BLACKJACK_EDGE_ROUNDS}} independently shuffled rounds, the estimated **player
return** per unit initially wagered is {{BLACKJACK_EDGE}}% with a standard error of
{{BLACKJACK_EDGE_STANDARD_ERROR}} percentage points. The record calls this the house edge
using the player-payoff sign convention. Its normal-approximation interval runs from
{{BLACKJACK_CI_LOW}}% to {{BLACKJACK_CI_HIGH}}%. The acceptance band spans
{{BLACKJACK_BAND_LOW}}% to {{BLACKJACK_BAND_HIGH}}%, and the record uses
{{BLACKJACK_PUBLISHED_POINT}}% as a separate literature-based reference point
[@baldwin1956optimum; @griffin1999theory]. The estimate falls in the acceptance band and the
record reports {{BLACKJACK_ACCEPTANCE_CHECKS_PASSED}} acceptance checks passed. The band
defines a regression tolerance. The interval describes sampling error in the measured return
under the implemented rules and policy.

The other records anchor different parts of the framework. Baccarat exercises the drawing
tableau and payouts by enumerating all reachable card-value sequences without replacement.
Kuhn poker supplies an analytic equilibrium value for comparison with the tabular oracle.
Leduc supplies a board-reveal problem with a larger game tree and a numerical solver.
In both cases, the oracle represents information sets independently of the engine. Exact
enumeration evaluates specified policies and best responses on that tree. A small best-response
gap supports the approximate equilibrium of the oracle policies under those rules. Evaluating
those policies through the engine checks how it implements the same rules. The shipped GNN
play policies enter the separate comparative study
[@kuhn1950poker; @southey2005bayes; @johanson2011accelerating]. Poker frequencies
check hand classification over exact combinatorial spaces. War and shuffle
diagnostics exercise repeated positions,
multiplicities, and seed addressing. The results chapter describes the scope of
these classical validation records.

![Examples of three validation designs. The Blackjack panel shows player return per unit initially staked for {{BLACKJACK_EDGE_ROUNDS}} independently shuffled rounds. Its interval describes sampling uncertainty, the shaded band is the acceptance range for the mean, and the dashed line is the recorded literature reference. The Baccarat bars give exact house edges checked by an independent analyzer, with paired seeded engine and rule-core checks for the fixed banker and tie wagers. Each shuffle point is the largest marginal position discrepancy for one deck divided by its own calibrated cutoff. These designs check distinct properties of the declared rules and sampler.](../../output/figures/validation_atlas.png){#fig:validation-atlas}

The numeric claims are rendered from the committed JSON records using
`docs/manuscript/hydration_bindings.json`. For example, the blackjack record's SHA-256 prefix is
{{BLACKJACK_RECORD_SHA256_SHORT}}. Hydration verifies the full digest and the field selected
for each value. Each record gives its generating command and the inputs relevant to its
calculation. The benchmark design chapter defines which changes in agent
behaviour can be attributed to a specified policy contrast.

A probability interval, an acceptance range, and a numerical tolerance
serve different purposes. The interval summarizes uncertainty over the
sampled Blackjack rounds. The range gives the rule-specific criterion
for accepting the sampled mean. In a deterministic enumeration or
inference calculation, a discrepancy threshold instead bounds numerical
agreement for a stated input. The inference audit uses that last kind of
check and compares model calculations on recorded decisions
[@fig:model-inference-audit].
