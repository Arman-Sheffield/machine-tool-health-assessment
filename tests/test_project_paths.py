"""
Tests for the ProjectPaths class in create_plots.py.
"""

from pathlib import Path

from create_plots import ProjectPaths


def test_project_paths_resolves_paths(tmp_path):
    features = tmp_path / "features"
    analysis = tmp_path / "analysis"
    output = tmp_path / "figures"

    paths = ProjectPaths.from_arguments(features, analysis, output)

    assert paths.features_dir == features.resolve()
    assert paths.analysis_dir == analysis.resolve()
    assert paths.output_dir == output.resolve()


def test_project_paths_creates_output_folder(tmp_path):
    output = tmp_path / "figures"

    paths = ProjectPaths.from_arguments(
        tmp_path / "features",
        tmp_path / "analysis",
        output,
    )

    assert not output.exists()

    paths.prepare_output_folder()

    assert output.exists()
    assert output.is_dir()
