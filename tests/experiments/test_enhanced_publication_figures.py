from __future__ import annotations

import json
import shutil

import pytest

from PIL import Image

from experiments.data.m5_sampling import (
    calculate_sha256,
)

from experiments.reports.generate_enhanced_tables import (
    load_report_data,
    build_publication_tables,
    write_publication_tables,
)

from experiments.reports.generate_enhanced_figures import (
    FIGURE_SPECIFICATIONS,
    DPI,
    load_verified_tables,
    generate_publication_figures,
    recovery_function_calls,
    figure2_paired_mase_effects,
)


@pytest.fixture(scope="module")
def publication_directory(tmp_path_factory):

    directory = tmp_path_factory.mktemp(
        "publication_tables"
    )

    dataset = load_report_data(
        "synthetic"
    )

    tables = build_publication_tables(
        [dataset]
    )

    write_publication_tables(
        tables=tables,

        datasets=[dataset],

        output_dir=directory,
    )

    return directory


@pytest.fixture(scope="module")
def verified_tables(publication_directory):

    tables, _ = load_verified_tables(
        publication_directory,

        "synthetic",
    )

    return tables


@pytest.fixture(scope="module")
def generated_figures(
    publication_directory,
    tmp_path_factory,
):

    output_dir = tmp_path_factory.mktemp(
        "publication_figures"
    )

    manifest = generate_publication_figures(
        table_directory=publication_directory,

        selection="synthetic",

        output_dir=output_dir,
    )

    return output_dir, manifest


def test_five_figure_specifications():

    assert len(FIGURE_SPECIFICATIONS) == 5


def test_verified_publication_tables_loaded(
    verified_tables,
):

    assert len(verified_tables) == 5


def test_all_figure_formats_generated(
    generated_figures,
):

    output_dir, manifest = generated_figures

    assert manifest["figure_count"] == 5

    assert len(
        manifest["output_checksums"]
    ) == 10

    for name in FIGURE_SPECIFICATIONS:

        assert (
            output_dir / f"{name}.png"
        ).exists()

        assert (
            output_dir / f"{name}.pdf"
        ).exists()


def test_png_resolution(
    generated_figures,
):

    output_dir, _ = generated_figures

    for name in FIGURE_SPECIFICATIONS:

        path = output_dir / f"{name}.png"

        with Image.open(path) as image:

            assert image.width > 1000

            assert image.height > 800

            horizontal_dpi, vertical_dpi = (
                image.info["dpi"]
            )

            assert horizontal_dpi == pytest.approx(
                DPI,
                abs=1,
            )

            assert vertical_dpi == pytest.approx(
                DPI,
                abs=1,
            )


def test_pdf_file_signatures(
    generated_figures,
):

    output_dir, _ = generated_figures

    for name in FIGURE_SPECIFICATIONS:

        path = output_dir / f"{name}.pdf"

        assert path.read_bytes().startswith(
            b"%PDF-"
        )


def test_figure_manifest_checksums(
    generated_figures,
):

    output_dir, manifest = generated_figures

    for filename, checksum in (
        manifest["output_checksums"].items()
    ):

        assert calculate_sha256(
            output_dir / filename
        ) == checksum

    saved = json.loads(
        (
            output_dir
            / "figures_manifest.json"
        ).read_text(encoding="utf-8")
    )

    assert saved == manifest


def test_transient_recovery_values(
    verified_tables,
):

    table = verified_tables[
        "tableS3_topology_by_failure_stage.csv"
    ]

    local = recovery_function_calls(
        table,
        "TRANSIENT",
        "STAGE_LOCAL",
    )

    restart = recovery_function_calls(
        table,
        "TRANSIENT",
        "FULL_RESTART",
    )

    assert local == [
        5.0,
        5.0,
        5.0,
        5.0,
        5.0,
    ]

    assert restart == [
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
    ]


def test_persistent_recovery_values(
    verified_tables,
):

    table = verified_tables[
        "tableS3_topology_by_failure_stage.csv"
    ]

    local = recovery_function_calls(
        table,
        "PERSISTENT",
        "STAGE_LOCAL",
    )

    restart = recovery_function_calls(
        table,
        "PERSISTENT",
        "FULL_RESTART",
    )

    assert local == [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
    ]

    assert restart == [
        0.0,
        2.0,
        4.0,
        6.0,
        8.0,
    ]


def test_inconsistent_recovery_values_rejected(
    verified_tables,
):

    table = verified_tables[
        "tableS3_topology_by_failure_stage.csv"
    ].copy()

    selected = table.index[
        (
            table["failure_mode"]
            == "TRANSIENT"
        )
        & (
            table["architecture"]
            == "FIVE_AGENT"
        )
        & (
            table["recovery_policy"]
            == "STAGE_LOCAL"
        )
    ][0]

    table.loc[
        selected,
        "mean_agent_function_calls",
    ] += 1.0

    with pytest.raises(ValueError):

        recovery_function_calls(
            table,
            "TRANSIENT",
            "STAGE_LOCAL",
        )


def test_invalid_bootstrap_interval_rejected(
    verified_tables,
):

    table = verified_tables[
        "table3_paired_mase_effects.csv"
    ].copy()

    table.loc[
        table.index[0],
        "bootstrap_lower_95",
    ] = 999.0

    with pytest.raises(ValueError):

        figure2_paired_mase_effects(table)


def test_corrupted_publication_input_rejected(
    publication_directory,
    tmp_path,
):

    destination = tmp_path / "corrupted"

    shutil.copytree(
        publication_directory,
        destination,
    )

    (
        destination
        / "table2_forecasting_performance.csv"
    ).write_text(
        "invalid,data\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_verified_tables(
            destination,
            "synthetic",
        )