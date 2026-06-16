from pathlib import Path


def test_core_directories_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "app").is_dir()
    assert (root / "data").is_dir()
    assert (root / "models").is_dir()
    assert (root / "src").is_dir()
    assert (root / ".github" / "workflows").is_dir()


def test_entrypoint_files_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "app" / "api.py").is_file()
    assert (root / "app" / "app.py").is_file()
    assert (root / "src" / "training.py").is_file()
    assert (root / "src" / "preprocessing.py").is_file()
    assert (root / "src" / "shap_analysis.py").is_file()
