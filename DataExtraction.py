"""
Extract (theorem, elaborated_term) pairs from a Lean 4 repository.

Given a GitHub URL or local path to a Lean 4 project, builds it with Lake,
then runs a Lean extraction script that loads the compiled environment and
pretty-prints each theorem's type and proof term.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


_EXTRACT_SCRIPT = Path(__file__).parent / "extract_theorems.lean"

# Directories to skip when discovering Lean source modules
_EXCLUDE_DIRS = {".lake", "lake-packages", "lean_packages", ".git"}


def extract_theorems(repo: str, pp_all: bool = True) -> list[dict]:
    """
    Extract theorem/proof-term pairs from a Lean 4 repository.

    Args:
        repo: GitHub URL (https:// or git@) or local filesystem path.
        pp_all: Use Lean's ``pp.all`` for fully explicit kernel-level output.

    Returns:
        List of dicts with keys ``name``, ``type``, ``proof_term``, ``module``.
    """
    tmp_dir = None
    try:
        repo_path, tmp_dir = _resolve_repo(repo)
        _lake_build(repo_path)
        modules = _discover_modules(repo_path)
        if not modules:
            raise RuntimeError(f"No Lean source modules found in {repo_path}")
        return _run_extraction(repo_path, modules, pp_all=pp_all)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_repo(repo: str) -> tuple[Path, Path | None]:
    """Return (repo_path, tmp_dir_to_cleanup | None)."""
    if _is_url(repo):
        tmp = Path(tempfile.mkdtemp(prefix="lean_extract_"))
        target = tmp / "repo"
        subprocess.run(
            ["git", "clone", "--depth", "1", repo, str(target)],
            check=True,
            capture_output=True,
            text=True,
        )
        return target, tmp

    path = Path(repo).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Repository path does not exist: {repo}")
    return path, None


def _is_url(s: str) -> bool:
    return bool(re.match(r"(https?://|git@)", s))


def _lake_build(repo_path: Path) -> None:
    # Fetch prebuilt Mathlib .olean files if available (much faster than compiling)
    subprocess.run(
        ["lake", "exe", "cache", "get"],
        cwd=repo_path,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        ["lake", "build"],
        cwd=repo_path,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"lake build failed:\n{result.stderr}")


def _discover_modules(repo_path: Path) -> list[str]:
    """Find Lean source modules, excluding Lake internals and the lakefile."""
    modules: list[str] = []
    for lean_file in sorted(repo_path.rglob("*.lean")):
        rel = lean_file.relative_to(repo_path)

        if any(part in _EXCLUDE_DIRS for part in rel.parts):
            continue
        if rel.name in ("lakefile.lean",):
            continue

        # Foo/Bar/Baz.lean  ->  Foo.Bar.Baz
        module = str(rel.with_suffix("")).replace(os.sep, ".")
        modules.append(module)

    return modules


def _run_extraction(
    repo_path: Path,
    modules: list[str],
    pp_all: bool,
) -> list[dict]:
    """Run the Lean extraction script via ``lake env lean --run``."""
    if not _EXTRACT_SCRIPT.exists():
        raise FileNotFoundError(
            f"Extraction script not found at {_EXTRACT_SCRIPT}"
        )

    cmd = ["lake", "env", "lean", "--run", str(_EXTRACT_SCRIPT)]
    if pp_all:
        cmd.append("pp.all")
    cmd.extend(modules)

    result = subprocess.run(
        cmd,
        cwd=repo_path,
        capture_output=True,
        text=True,
        timeout=600000,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Lean extraction failed:\n{result.stderr}")

    output = result.stdout.strip()
    if not output:
        return []

    try:
        data = json.loads(output)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"Failed to parse extraction output: {e}\n"
            f"Raw output (first 1000 chars): {output[:1000]}"
        )

    if not isinstance(data, list):
        raise RuntimeError(f"Expected JSON array, got {type(data).__name__}")

    return data
