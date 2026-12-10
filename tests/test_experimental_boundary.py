"""Nothing outside formula.capsysred.experimental and tests/experimental imports the package:
the release is built and tested without it."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTAL = "formula.capsysred.experimental"


def _imports(path, package):
    """Modules imported by `path`; `package` is the dotted name its relative imports start from."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parts = package.split(".")[:len(package.split(".")) - node.level + 1] if node.level else []
            module = ".".join(parts + ([node.module] if node.module else []))
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)


def test_only_experimental_imports_experimental():
    offenders = []
    for top, skip in ((ROOT / "src", ROOT / "src/formula/capsysred/experimental"),
                      (ROOT / "tests", ROOT / "tests/experimental")):
        for path in sorted(top.rglob("*.py")):
            if skip in path.parents:
                continue
            package = ".".join(path.parent.relative_to(top).parts)
            if any(name == EXPERIMENTAL or name.startswith(EXPERIMENTAL + ".")
                   for name in _imports(path, package)):
                offenders.append(path.relative_to(ROOT).as_posix())
    assert offenders == []
