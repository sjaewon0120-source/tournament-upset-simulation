"""Load the single source of parameters: parameter.toml (lecture 19)."""

from pathlib import Path
import tomllib

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_parameters(path=None):
    """Read parameter.toml and return it as a nested dict."""
    path = Path(path) if path is not None else PROJECT_ROOT / "parameter.toml"
    with open(path, "rb") as file:
        return tomllib.load(file)


def project_path(relative):
    """Resolve a path from parameter.toml relative to the project folder."""
    return PROJECT_ROOT / relative
