from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def path(rel: str) -> Path:
    return ROOT / rel


def require_checkout() -> None:
    if not (ROOT / "pyproject.toml").is_file():
        raise RuntimeError(f"protein_md resolves its data directory to {ROOT}, which is not a checkout; "
                           "install it in editable mode from the repository root: pip install -e .")
