from pathlib import Path

from src.data.path_resolver import DatasetPathResolver


def test_project_root_is_correct():
    resolver = DatasetPathResolver()

    assert resolver.project_root.exists()
    assert resolver.project_root.is_dir()
    assert (resolver.project_root / "src").exists()
    assert (resolver.project_root / "tests").exists()


def test_dataset_paths_are_correct():
    resolver = DatasetPathResolver()

    assert resolver.raw_dataset_dir("m5") == (
        resolver.raw_root / "m5"
    )

    assert resolver.interim_dataset_dir("m5") == (
        resolver.interim_root / "m5"
    )

    assert resolver.processed_dataset_dir("m5") == (
        resolver.processed_root / "m5"
    )


def test_dataset_directories_can_be_created(tmp_path):
    resolver = DatasetPathResolver(tmp_path)

    paths = resolver.ensure_dataset_directories("test_dataset")

    assert paths["raw"].exists()
    assert paths["interim"].exists()
    assert paths["processed"].exists()

    assert all(isinstance(path, Path) for path in paths.values())