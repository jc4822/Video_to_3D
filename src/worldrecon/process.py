from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class ToolMissingError(RuntimeError):
    pass


def resolve_executable(name_or_path: str) -> str:
    candidate = Path(name_or_path)
    if candidate.exists():
        return str(candidate)

    resolved = shutil.which(name_or_path)
    if resolved:
        return resolved

    raise ToolMissingError(
        f"Could not find executable '{name_or_path}'. Install it or pass its full path."
    )


def run_command(command: list[str], *, cwd: Path | None = None) -> None:
    print("\n$ " + " ".join(command))
    completed = subprocess.run(command, cwd=cwd)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {command[0]}")
