import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_hygiene", ROOT / "scripts" / "check_hygiene.py")
hyg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hyg)


def test_tracked_files_are_clean():
    assert hyg.check(hyg.files(staged=False)) == []


def test_rules_catch_bad_paths():
    probs = hyg.check(["data/raw/train.csv", "artifacts/oof/E1.parquet", "notebooks/x.csv", "kaggle.json",
                       "docs/chat_transcript.md"])
    assert len(probs) >= 5


def test_secret_pattern_detects_tokens():
    fake = "gh" + "o_" + "A" * 36
    assert any(p.search(fake) for p in hyg.SECRET_PATTERNS)
    assert any(p.search("KGAT_" + "b" * 32) for p in hyg.SECRET_PATTERNS)
