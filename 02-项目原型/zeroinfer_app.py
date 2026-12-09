"""GUI entry point; also acts as a hidden CLI worker in the frozen executable."""

from __future__ import annotations

import sys


def _restore_cli_streams() -> None:
    """A --windowed PyInstaller app has no Python stdout/stderr by default.

    The GUI starts a hidden child process with stdout/stderr pipes for CLI
    commands, so bind those inherited handles explicitly in the child.
    """
    import io
    import os

    for name, descriptor in (("stdout", 1), ("stderr", 2)):
        if getattr(sys, name, None) is None:
            try:
                stream = os.fdopen(descriptor, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)
            except OSError:
                stream = io.StringIO()
            setattr(sys, name, stream)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        _restore_cli_streams()
        from zeroinfer.cli import main as cli_main

        return cli_main(sys.argv[2:])
    from zeroinfer.gui import launch

    launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
