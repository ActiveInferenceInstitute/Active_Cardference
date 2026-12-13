# How tensor declarations support numerical verification {#sec:gnn-supplement}

## Shipped model files and what they specify

Cardference uses Generalized Notation Notation (GNN) to describe discrete
generative models. The shipped play documents declare categorical likelihoods,
action-conditioned transitions, log preferences, initial state priors, and
policy priors. The runtime binds these declarations to the game. It supplies
the named state labels and the observation and action encoders, checks the
arrays and their declared dependencies, and uses an engine-projected view
of the acting seat [@smekal2023gnn; @dacosta2020discrete].

The [Kuhn play document](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/kuhn_play.gnn.md) supplies every array in the tensor reference [@fig:kuhn-model-reference].
[Five-card Draw](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/draw5_play.gnn.md) uses the same schema and encodes each legal
replacement mask through the cards it retains. [Hanabi](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/hanabi_play.gnn.md)
encodes clues and card moves with the evidence visible to the acting seat.
The [shipped model catalog](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/README.md) lists the corresponding documents for
the other games. These profiles score the legal moves exposed by the rule
engine. War's automatic path has no player decision.

The following selected lines from the Kuhn play document illustrate
the source syntax. `GNNVersionAndFlags` names the notation version used
by the document. The upstream parser's software release is pinned
separately in `specs/gnn-pin.json` [@friedman2026gnn].

```text
## GNNVersionAndFlags
GNN v1.1

## StateSpaceBlock
s_f0[3,1,type=int]
s_f1[3,1,type=int]
o_m0[3,1,type=int]
A_m0[3,3,type=float]
B_f1[3,3,12,type=float]

## Connections
s_f0-A_m0
s_f0-B_f1
B_f1>s_f1
u_c1-B_f1

## InitialParameterization
C_m1={(-2.000000000000000,0.000000000000000,2.000000000000000)}

## Time
ModelTimeHorizon=1

## CardGameBinding
cards:game=kuhn
cards:deck=kuhn3
cards:seat_mode=relative
cards:controls=pass,bet,fold,call
cards:A_source=declared(context_and_consequence)
cards:B_source=declared(sticky_context_and_control_forecast)
```

The likelihood `A_m0` is indexed by observed rank, then current outlook.
The transition `B_f1` is indexed by successor consequence, current outlook,
then control. The control axis groups pass, bet, fold, and call, in that
order, with adverse, neutral, and favorable cues within each group. A
probability column sums over the leading observation or successor axis.
The log-preference vector `C_m1` follows the order of consequence
observations, and `C_m0` follows the order of context observations. The
state priors `D_f0` and `D_f1` follow factor-state order, and `E` follows
the renderer's policy table.

At the opening, the encoded rank conditions the outlook. The forecast
likelihood `A_m1` is the identity, and a uniform evidence vector in
that modality contributes a constant during filtering. At subsequent
focal decisions, the previous belief is propagated with the control
of the move actually committed. The agent uses each eligible control
to forecast observations, combines expected log preference with the
predicted information gain about its model states, and ranks moves
using that score and the policy prior. The
[full-precision tensor data for this edition](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/output/%66igures/kuhn_play_tensors.json) and the recorded inference example
show the same declared model [@fig:inference-atlas; @sec:active-inference].

![Which arrays determine the audited Kuhn move? Likelihood rows are observations and columns are parent states. Outlook transition rows are successor outlooks, and consequence transition rows are forecast categories. Consequence slices are grouped by move and cue. The plate labels rounded probabilities, log preferences, state priors, and the policy prior for the declared executable model. The linked tensor export supplies full precision. These arrays define a seat-relative ordinal forecast.](../../output/figures/kuhn_model_reference.png){#fig:kuhn-model-reference}

## Recompute the opening scores for pass and bet {#recompute-the-opening-score-ordering}

The following calculation selects axes by their declared labels and
uses the same tensor operations as the [worked opening](#kuhn-worked-opening).
It computes only the consequence terms
that differ between the legal moves in this example. Both moves share
the outlook term and have the same policy prior.

```{.text data-language="python"}
import numpy as np
from gnn_cards.aif.decision_models import profile_codec
from gnn_cards.api import Observation
from gnn_cards.dashboard.model_inspection import inspect_tensor

model = "kuhn-play"
likelihood = inspect_tensor(model, "A_m0")
transition = inspect_tensor(model, "B_f1")
prior = np.asarray(inspect_tensor(model, "D_f0")["values"])
preference = np.asarray(inspect_tensor(model, "C_m1")["values"])
rank_labels = likelihood["axes"][0]["labels"]
rank_table = np.asarray(likelihood["values"])
forecast_table = np.asarray(transition["values"])
_, encode_action = profile_codec("kuhn")

for rank, expected in (("Queen", "pass"), ("King", "bet")):
    rank_index = rank_labels.index(rank)
    observation = Observation(player=0, visible={}, private={"card_index": rank_index})
    outlook = prior * rank_table[rank_index]
    outlook /= outlook.sum()
    scores = {}
    for move in ("pass", "bet"):
        control = encode_action(observation, move)[-1]
        forecast = forecast_table[:, :, control] @ outlook
        support = forecast > 0
        entropy = -np.dot(forecast[support], np.log(forecast[support]))
        scores[move] = np.dot(preference, forecast) + entropy
    assert max(scores, key=scores.__getitem__) == expected
```

The calculation uses the same declared outlook and consequence axes
as the inspected model. The card-aware response calculation
[@eq:aif-kuhn-posterior] instead conditions on a rank-specific betting
likelihood. Its input is an opponent strategy, so the full tensor
reference for the opening forecast cannot supply it.

## Inspect a slice and run a fixed or adaptive agent

In the checkout, start Python with `uv run --locked python` using the
project's pinned `uv`. An environment with the distribution installed also
works. The following code prints the runtime parser identity, model
document digest, and transition matrix for a favorable bet cue in the
row and column order reported by the inspector.

```{.text data-language="python"}
import numpy as np
from gnn_cards.dashboard.model_inspection import (
    inspect_model,
    inspect_tensor,
)

info = inspect_model("kuhn-play")
tensor = inspect_tensor("kuhn-play", "B_f1")
rows, columns, controls = tensor["axes"]
choice = controls["labels"].index("bet / favorable cue")
matrix = np.asarray(tensor["values"])[..., choice]
assert np.allclose(matrix.sum(axis=0), 1)
print(info["runtime_parser"])
print(info["document"]["sha256"])
print(rows["labels"], columns["labels"])
print(matrix)
```

The fixed agent uses those shipped arrays. Learning modes `"a"`, `"b"`,
and `"ab"` fit the likelihoods, transitions, or both. The learner
accumulates belief-weighted counts from the seat's encoded cues and
executed controls. A category derived from the seat's settled payoff
supplies evidence for the final consequence transition. Counts apply at
settlement. The fit preserves structural zeros, deterministic columns,
and the declared preferences and priors. Checkpoints bind the fitted
arrays and their Dirichlet concentrations to the source document digest.
Import freezes updates by default, while `adapt_checkpoint=True` resumes
adaptation [@sec:active-inference; @sec:benchmark-methods].

The next example runs complete Kuhn hands. The fixed and adaptive agents
start from the same model and deal. The fitted checkpoint is evaluated
under a separate seed and checked for mutation.

```{.text data-language="python"}
from gnn_cards.aif import build_game_gnn_agent
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.games import load_game

game = load_game("kuhn")
fixed = build_game_gnn_agent("kuhn", seat=0)
adaptive = build_game_gnn_agent("kuhn", seat=0, learning="ab")

def run_hand(agent, seed):
    peers = [agent, FirstLegalAgent()]
    return Orchestrator(game, peers, SeedTree(seed)).play_episode(0)

run_hand(fixed, seed=7)
run_hand(adaptive, seed=7)
checkpoint = adaptive.learning_checkpoint()
assert checkpoint is not None and checkpoint["episodes"] == 1
frozen = build_game_gnn_agent("kuhn", seat=0, checkpoint=checkpoint)
run_hand(frozen, seed=8)
assert frozen.learning_checkpoint() == checkpoint
print(checkpoint["updates"])
```

## Analytical probes for checking the declared arrays {#analytical-probes-and-verification}

The analytical documents declare model structure and derivation settings.
Entries such as `cards:A_source=derived(shoe=eight_deck)` in the Baccarat
document describe how its binding obtains the numeric arrays.
The [Kuhn probe](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/specs/kuhn_aif_p1.gnn.md) starts from the first seat, represents opponent
rank and a coarse betting node, and uses a specified opponent policy.
The [Leduc probe](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/leduc_aif_p1.gnn.md) models the betting and board-reveal sequence
under its rank and opponent abstractions. The [Blackjack probe](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/blackjack_aif_p1.gnn.md)
derives hit and stand consequences under its dealer and shoe assumptions.
The [Baccarat probe](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/baccarat_aif_p1.gnn.md) enumerates coup outcome probabilities
under the specified finite shoe and maps outcomes to wager settlement.
These models provide distinct analytic checks and examples for
inspection [@tbl:gnn-models; @fig:model-tensor-atlas].

The installed application verifies the shipped document bytes and parses
them with the pinned upstream GNN package. Cardference binds the results
and runs NumPy state and policy inference during play. `./run.sh gnn`
compares this upstream binding with Cardference's local reference on the
same bytes, including tensor and policy-table agreement and numerical
agreement on synthetic observations [@fig:gnn-execution-paths]. The
optional `aif` extra supplies the pymdp backend for fixed models. Its
equivalence fixtures compare posteriors, policy scores, and policy
probabilities for analytical Kuhn and Blackjack. They also check prior
propagation in analytical Kuhn and across synthetic cue sequences for the
shipped play models [@heins2022pymdp; @pymdp2026software]. The following
checkout commands exercise backend equivalence and upstream conformance.

```{.text data-language="sh"}
uv sync --locked --extra dev --extra aif
GATE_REQUIRE_PYMDP=1 ./run.sh test
./run.sh gnn
```

For the shipped play profiles, the [trajectory audit](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/validation/golden/model_inference_audit.json) independently
enumerates model states, checks propagated priors and policy arithmetic,
and checks the correspondence between modeled controls and enabled
engine moves. The [learning archive](https://github.com/ActiveInferenceInstitute/Active_Cardference/tree/paper-v1/output/benchmarks/learning-study-cee4b482) separately records
the frozen evaluation, source identities, training checkpoints, and
ordered payoffs. The archived experiments used the local reader and
NumPy. These checks establish the calculations on their specified inputs.
Classical game records and matched policy comparisons
supply additional evidence about the game rules and policy outcomes
[@fig:model-inference-audit; @sec:classical-results].
