import importlib


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("DANA_EXP_002", str(tmp_path))
    import dana_verif.config as cfg

    cfg = importlib.reload(cfg)
    assert cfg.EXP_002 == tmp_path
    assert cfg.EXP_001.name == "EXP_001"


def test_scripts_have_no_hardcoded_paths():
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for f in scripts.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert "E:\\" not in text and "Desktop" not in text, f.name
