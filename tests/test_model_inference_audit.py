"""Independent joint marginalization and shipped audit receipt checks."""

from __future__ import annotations

import numpy as np
from scripts.manuscript.build_inference_audit import build_audit, exact_marginals

from gnn_cards.aif.model import DerivedModel
from gnn_cards.games import available_games, read_game_declaration
from gnn_cards.validation.golden import load_record


def test_joint_reference_conditions_correlated_factors() -> None:
    equal = np.eye(2)
    prior = (np.array([0.8, 0.2]), np.array([0.3, 0.7]))
    model = DerivedModel(
        name="correlated binary evidence",
        factor_names=("left", "right"),
        factor_dims=(2, 2),
        modality_names=("match",),
        modality_dims=(2,),
        control_names=("noop-left", "noop-right"),
        control_dims=(1, 1),
        a_dependencies=((0, 1),),
        b_dependencies=((0,), (1,)),
        A=(np.stack([equal, 1 - equal]),),
        B=(equal[..., None], equal[..., None]),
        C=(np.zeros(2),),
        D=prior,
        E=np.ones(1),
    )
    left, right = exact_marginals(model, [np.array([1.0, 0.0])], prior)
    expected = np.array([0.24, 0.14]) / 0.38
    np.testing.assert_allclose(left, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(right, expected, rtol=0, atol=1e-14)


def test_committed_inference_audit_rebuilds() -> None:
    audit = build_audit()
    assert audit == load_record("model_inference_audit")
    assert {row["game"] for row in audit["games"]} == set(available_games()) - {"war"}
    assert audit["summary"]["later_decisions"] > 0
    for row in audit["games"]:
        minimum, maximum = read_game_declaration(row["game"]).player_bounds
        supported_counts = list(range(minimum, maximum + 1))
        assert [setting["players"] for setting in row["players"]] == supported_counts
        assert row["first_decisions"] + row["later_decisions"] == row["decisions"]
        assert all(setting["decision_seats"] == list(range(setting["players"]))
                   for setting in row["players"])
        if row["game"] != "baccarat":
            assert row["later_decisions"] > 0
        assert all(case["enabled_actions"] == case["mapped_actions"] for case in row["cases"])
        assert all(
            (case["decision"] == 0) == (case["prior_source"] == "initial")
            for case in row["cases"]
        )
