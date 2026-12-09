#!/usr/bin/env python3
"""Compile the published play-model source profiles into complete GNN documents."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from textwrap import fill
from typing import TypeGuard

from gnn_cards.aif.decision_models import PROFILE_VERSION, DecisionProfile, game_play_profile
from gnn_cards.gnn.play_documents import PLAY_MANIFEST, PLAY_TEMPLATES

_CONTEXT = ("adverse", "balanced", "favorable")
_CUE_WEIGHT = 0.9
_SIGNAL_ACCURACY = 0.75
_CONTEXT_STICKINESS = 0.65
_BALANCED_LOGIT = 0.45


type Parameter = int | float | Sequence[Parameter]


def _scalar(value: Parameter) -> TypeGuard[int | float]:
    return isinstance(value, (int, float))


def _group(value: Parameter) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.15f}"
    return "(" + ",".join(map(_group, value)) + ")"


def _parameter(name: str, value: Sequence[Parameter]) -> str:
    # The pinned parser preserves up to three numeric axes. Vectors use one row.
    body = _group(value) if all(map(_scalar, value)) else ",".join(map(_group, value))
    return name + "={" + body + "}"


def _transition(profile: DecisionProfile) -> list[list[list[float]]]:
    """One column for every latent context and control/evidence pair."""

    columns = []
    for context in range(3):
        row = []
        for control in profile.controls:
            for evidence in range(3):
                location = (
                    control.bias + _CUE_WEIGHT * (evidence - 1)
                    + control.sensitivity * (context - 1)
                )
                weights = (math.exp(-location), math.exp(_BALANCED_LOGIT), math.exp(location))
                total = sum(weights)
                row.append(tuple(weight / total for weight in weights))
        columns.append(row)
    return [
        [[column[outcome] for column in context] for context in columns]
        for outcome in range(3)
    ]


def render(profile: DecisionProfile) -> bytes:
    n_controls = len(profile.control_labels)
    signal = [
        [_SIGNAL_ACCURACY if row == column else (1 - _SIGNAL_ACCURACY) / 2 for column in range(3)]
        for row in range(3)
    ]
    context = [
        [[(1 - _CONTEXT_STICKINESS) / 3 + _CONTEXT_STICKINESS * (row == col)] for col in range(3)]
        for row in range(3)
    ]
    parameters = "\n".join(
        _parameter(name, value)
        for name, value in {
            "A_m0": signal,
            "A_m1": [[float(row == column) for column in range(3)] for row in range(3)],
            "B_f0": context,
            "B_f1": _transition(profile),
            "C_m0": [0.0, 0.0, 0.0],
            "C_m1": [-2.0, 0.0, 2.0],
            "D_f0": [1 / 3] * 3,
            "D_f1": [0.0, 1.0, 0.0],
            "E": [1 / n_controls] * n_controls,
        }.items()
    )
    title = {
        "draw5": "Five-card Draw", "holdem": "Texas Hold'em", "uno": "UNO",
        "kuhn": "Kuhn Poker", "leduc": "Leduc Poker",
    }.get(profile.game, profile.game.title())
    annotation = fill(profile.annotation, 78)
    names = ",".join(profile.control_names)
    return f"""# GNN model for {title} play

## GNNSection
{profile.game.title()}PlayForecast

## GNNVersionAndFlags
GNN v1.1

## ModelName
{title} seat-relative play forecast

## ModelAnnotation
{annotation}

The latent outlook states are {", ".join(_CONTEXT)}. The context sensor reports
{", ".join(profile.signal_labels)}. The one-step consequence states are
{", ".join(profile.forecast_labels)}. Consequence is a forecast modality and
has a uniform, neutral observation during perception. Each legal engine move
maps to a semantic control with one of three observable evidence levels. All
mapped moves are compared by the policy posterior. Moves with the same control
and evidence level share a score.

Transition probabilities are specified model assumptions. A control's location
uses its named bias, its context slope and a {_CUE_WEIGHT:g} evidence weight.
Forecast logits are negative location, {_BALANCED_LOGIT:g}, and positive location.
The model uses the seat projection and fixed model parameters.

## StateSpaceBlock
s_f0[3,1,type=int]
s_f1[3,1,type=int]
o_m0[3,1,type=int]
o_m1[3,1,type=int]
u_c1[{n_controls},1,type=int]
A_m0[3,3,type=float]
A_m1[3,3,type=float]
B_f0[3,3,1,type=float]
B_f1[3,3,{n_controls},type=float]
C_m0[3,type=float]
C_m1[3,type=float]
D_f0[3,type=float]
D_f1[3,type=float]
E[{n_controls},type=float]
G[{n_controls},type=float]
t[1,type=int]

## Connections
D_f0-s_f0
D_f1-s_f1
s_f0-A_m0
s_f1-A_m1
A_m0-o_m0
A_m1-o_m1
s_f0-B_f0
s_f0-B_f1
B_f1>s_f1
u_c1-B_f1
t-s_f0
t-s_f1
E>G
C_m0>G
C_m1>G
G>u_c1

## InitialParameterization
{parameters}

## Equations
Q(s) = sigma(ln D + ln A^T o)
Q(s_next | u) = B(u) Q(s)
Q(pi) = sigma(ln E - gamma G(pi))

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=1

## ActInfOntologyAnnotation
s_f0=HiddenState
s_f1=HiddenState
o_m0=Observation
o_m1=Observation
A_m0=LikelihoodMatrix
A_m1=LikelihoodMatrix
B_f0=TransitionMatrix
B_f1=TransitionMatrix
C_m0=LogPreferenceVector
C_m1=LogPreferenceVector
D_f0=Prior
D_f1=Prior
E=PolicyPrior
G=ExpectedFreeEnergy
u_c1=Action

## CardGameBinding
cards:game={profile.game}
cards:deck={profile.deck}
cards:focal_seat=0
cards:seat_mode=relative
cards:profile={PROFILE_VERSION}
cards:controls={names}
cards:A_source=declared(context_and_consequence)
cards:B_source=declared(sticky_context_and_control_forecast)
cards:C_source=declared(consequence_log_preferences)
cards:D_source=declared(initial_outlook)
cards:E_source=declared(uniform_controls)

## Footer
{profile.game.title()}PlayForecast

## Signature
Generated by scripts/generate_play_gnn.py
""".encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace templates and byte lock")
    args = parser.parse_args()
    digests = {}
    changed = []
    for game, path in PLAY_TEMPLATES.items():
        content = render(game_play_profile(game))
        digests[game] = hashlib.sha256(content).hexdigest()
        if args.write:
            path.write_bytes(content)
        elif not path.is_file() or path.read_bytes() != content:
            changed.append(path.name)
    manifest = (json.dumps(digests, indent=2, sort_keys=True) + "\n").encode()
    if args.write:
        PLAY_MANIFEST.write_bytes(manifest)
    elif not PLAY_MANIFEST.is_file() or PLAY_MANIFEST.read_bytes() != manifest:
        changed.append(PLAY_MANIFEST.name)
    if changed:
        raise SystemExit("Regenerate changed GNN sources: " + ", ".join(changed))
    print(f"Verified {len(digests)} complete GNN play documents.")


if __name__ == "__main__":
    main()
