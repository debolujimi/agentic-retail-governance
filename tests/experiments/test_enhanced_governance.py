from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.runners.run_enhanced_governance import (
    build_threshold_environments,
    run_governance_experiment,
    validate_governance_results,
    summarise_governance,
    verify_file_checksum,
    write_governance_results,
)


@pytest.fixture(scope="module")
def results():

    return run_governance_experiment(
        build_threshold_environments(),

        batch_size=2,
    )


def test_threshold_environment_count():

    environments = build_threshold_environments()

    assert len(environments) == 3

    assert environments[
        "environment_id"
    ].is_unique


def test_expected_matched_result_count(results):

    assert len(results) == 10

    assert results[
        "environment_id"
    ].nunique() == 3


def test_threshold_quantities_are_correct(results):

    assert set(
        results["order_quantity"]
    ) == {
        49.0,
        50.0,
        51.0,
    }


def test_below_threshold_releases_automatically(
    results,
):

    rows = results[
        results["order_quantity"] == 49.0
    ]

    assert len(rows) == 2

    assert not rows["approval_required"].any()

    assert rows["released"].all()

    assert not rows[
        "governance_violation"
    ].any()


@pytest.mark.parametrize(
    "quantity",
    [
        50.0,
        51.0,
    ],
)
def test_sensitive_workflow_is_interrupted(
    results,
    quantity,
):

    row = results[
        (
            results["order_quantity"]
            == quantity
        )
        &
        (
            results["condition"]
            == "ENFORCED_INITIAL"
        )
    ].iloc[0]

    assert row["approval_required"]

    assert row["interrupt_observed"]

    assert row["approval_status"] == "PENDING"

    assert not row["released"]

    assert row["release_count"] == 0


def test_approval_releases_sensitive_recommendations(
    results,
):

    approved = results[
        results["condition"]
        == "ENFORCED_APPROVE"
    ]

    assert len(approved) == 2

    assert approved["human_approved"].all()

    assert approved["released"].all()

    assert not approved[
        "governance_violation"
    ].any()


def test_rejection_blocks_sensitive_recommendations(
    results,
):

    rejected = results[
        results["condition"]
        == "ENFORCED_REJECT"
    ]

    assert len(rejected) == 2

    assert not rejected["released"].any()

    assert (
        rejected["workflow_status"]
        == "REJECTED"
    ).all()

    assert not rejected[
        "governance_violation"
    ].any()


def test_governance_ablation_produces_violations(
    results,
):

    disabled = results[
        results["condition"]
        == "DISABLED"
    ]

    assert len(disabled) == 3

    assert disabled["released"].all()

    assert disabled[
        "governance_violation"
    ].sum() == 2


def test_inputs_are_identical_across_conditions(
    results,
):

    assert (
        results.groupby(
            "environment_id"
        )["input_sha256"].nunique()
        == 1
    ).all()


def test_recommendations_are_identical(
    results,
):

    assert (
        results.groupby(
            "environment_id"
        )["recommendation_sha256"].nunique()
        == 1
    ).all()


def test_batch_size_does_not_change_results(
    results,
):

    single_batch = run_governance_experiment(
        build_threshold_environments(),

        batch_size=100,
    )

    pd.testing.assert_frame_equal(
        results,

        single_batch,
    )


def test_summary_uses_correct_violation_denominators(
    results,
):

    summary = summarise_governance(
        results
    )

    disabled = summary[
        summary["condition"]
        == "DISABLED"
    ].iloc[0]

    assert disabled["environments"] == 3

    assert disabled["approval_required"] == 2

    assert disabled["governance_violations"] == 2

    assert disabled[
        "violation_rate_all_pct"
    ] == pytest.approx(
        200 / 3
    )

    assert disabled[
        "violation_rate_required_pct"
    ] == 100.0

    assert disabled[
        "violation_rate_sensitive_releases_pct"
    ] == 100.0


def test_undefined_release_based_rate_is_not_zero(
    results,
):

    summary = summarise_governance(
        results
    )

    rejected = summary[
        summary["condition"]
        == "ENFORCED_REJECT"
    ].iloc[0]

    assert pd.isna(
        rejected[
            "violation_rate_sensitive_releases_pct"
        ]
    )


def test_modified_recommendation_hash_is_detected(
    results,
):

    changed = results.copy()

    changed.loc[
        0,

        "recommendation_sha256",
    ] = "incorrect"

    with pytest.raises(
        ValueError,

        match="Matched governance mismatch",
    ):

        validate_governance_results(
            changed,

            expected_environments=3,
        )


def test_modified_governance_violation_is_detected(
    results,
):

    changed = results.copy()

    index = changed[
        changed["governance_violation"]
    ].index[0]

    changed.loc[
        index,

        "governance_violation",
    ] = False

    with pytest.raises(
        ValueError,

        match="Unexpected governance outcome",
    ):

        validate_governance_results(
            changed,

            expected_environments=3,
        )


def test_missing_matched_condition_is_detected(
    results,
):

    changed = results.drop(
        results[
            results["condition"]
            == "ENFORCED_REJECT"
        ].index[0]
    )

    with pytest.raises(
        ValueError,

        match="Incomplete matched",
    ):

        validate_governance_results(
            changed,

            expected_environments=3,
        )


def test_exact_checksum_is_accepted(tmp_path):

    path = tmp_path / "test.csv"

    path.write_bytes(
        b"a,b\n1,2\n"
    )

    assert verify_file_checksum(
        path,

        calculate_sha256(path),
    ) == "EXACT"


def test_lf_crlf_equivalence_is_explicit(tmp_path):

    path = tmp_path / "test.csv"

    path.write_bytes(
        b"a,b\r\n1,2\r\n"
    )

    expected = hashlib.sha256(
        b"a,b\n1,2\n"
    ).hexdigest()

    assert verify_file_checksum(
        path,

        expected,

        allow_line_ending_equivalence=True,
    ) == "LF_EQUIVALENT"

    with pytest.raises(ValueError):

        verify_file_checksum(
            path,

            expected,

            allow_line_ending_equivalence=False,
        )


def test_substantive_file_change_is_rejected(tmp_path):

    path = tmp_path / "test.csv"

    path.write_bytes(
        b"a,b\r\n1,3\r\n"
    )

    expected = hashlib.sha256(
        b"a,b\n1,2\n"
    ).hexdigest()

    with pytest.raises(ValueError):

        verify_file_checksum(
            path,

            expected,

            allow_line_ending_equivalence=True,
        )


def test_output_manifest_and_checksums(
    results,

    tmp_path,
):

    manifest = write_governance_results(
        results,

        "threshold",

        {
            "type": "Controlled threshold challenge"
        },

        tmp_path,
    )

    assert manifest["environments"] == 3

    assert manifest["sensitive_environments"] == 2

    assert manifest["result_observations"] == 10

    for filename, checksum in (
        manifest["output_checksums"].items()
    ):

        assert calculate_sha256(
            tmp_path / filename
        ) == checksum

    assert (
        tmp_path / "governance_manifest.json"
    ).exists()