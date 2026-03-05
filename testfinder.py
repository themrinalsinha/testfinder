"""
testfinder
"""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

TEST_FILE_REGEX = re.compile(
    r"(tests\.py$)|(test_.*?\.py$)|(.*_test.py)|(tests/__init__\.py)"
)
TEST_CLASS_REGEX = re.compile(r"class\s+(\w+)[:(]")
TEST_CLASS_METHOD_REGEX = re.compile(r"^\s+def\s+(test\w*)\(")
TEST_FUNCTION_REGEX = re.compile(r"^def\s+(test\w*)\(")
PARAMETERIZED_EXPAND_RE = re.compile(r"^\s*@parameterized\.expand\(")
PYTEST_PARAMETRIZE_RE = re.compile(r"^\s*@pytest\.mark\.parametrize\(")


def _ast_node_to_str(node: ast.expr) -> str:
    """Convert a simple AST node to a string for use in test IDs."""
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if isinstance(node.operand, ast.Constant):
            return f"-{node.operand.value}"
    return "?"


def _count_top_level_entries(text: str) -> int:
    """Count comma-separated top-level entries in a list/sequence body."""
    depth = 0
    has_entry = False
    count = 0
    for c in text:
        if c in ("(", "[", "{"):
            depth += 1
        elif c in (")", "]", "}"):
            depth -= 1
        elif c == "," and depth == 0:
            count += 1
            has_entry = True
        elif not c.isspace():
            has_entry = True
    return count + 1 if has_entry else 0


def _parse_parameterized_expand(decorator_text: str) -> list[str]:
    """
    Parse ``@parameterized.expand([...])`` and return a list of name suffixes
    (e.g. ``["0", "1_foo_bar", "2"]``) that the ``parameterized`` library would
    append to the test function name.
    """
    bracket_start = decorator_text.find("[")
    if bracket_start == -1:
        return []

    depth = 0
    bracket_end = -1
    for i in range(bracket_start, len(decorator_text)):
        c = decorator_text[i]
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                bracket_end = i
                break

    if bracket_end == -1:
        return []

    list_text = decorator_text[bracket_start : bracket_end + 1]

    try:
        params = ast.literal_eval(list_text)
        suffixes: list[str] = []
        for i, param in enumerate(params):
            first = param[0] if isinstance(param, (tuple, list)) and param else param
            if isinstance(first, str):
                sanitized = re.sub(r"[^a-zA-Z0-9]", "_", first).strip("_")
                suffixes.append(f"{i}_{sanitized}" if sanitized else str(i))
            else:
                suffixes.append(str(i))
        return suffixes
    except (ValueError, SyntaxError):
        count = _count_top_level_entries(decorator_text[bracket_start + 1 : bracket_end])
        return [str(i) for i in range(count)]


def _parse_pytest_parametrize(decorator_text: str) -> list[str]:
    """
    Parse ``@pytest.mark.parametrize(argnames, argvalues)`` and return a list
    of pytest-style test IDs (e.g. ``["1-2", "3-4"]``).
    """
    paren_pos = decorator_text.find("parametrize")
    if paren_pos == -1:
        return []
    paren_start = decorator_text.find("(", paren_pos)
    if paren_start == -1:
        return []

    depth = 0
    paren_end = -1
    for i in range(paren_start, len(decorator_text)):
        c = decorator_text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                paren_end = i
                break

    if paren_end == -1:
        return []

    args_text = decorator_text[paren_start + 1 : paren_end]
    try:
        parsed = ast.parse(f"_f({args_text})", mode="eval")
        call = parsed.body
        if not isinstance(call, ast.Call) or len(call.args) < 2:
            return []

        argvalues_node = call.args[1]
        if not isinstance(argvalues_node, ast.List):
            return []

        ids: list[str] = []
        for elt in argvalues_node.elts:
            if isinstance(elt, ast.Tuple):
                ids.append("-".join(_ast_node_to_str(v) for v in elt.elts))
            else:
                ids.append(_ast_node_to_str(elt))
        return ids
    except (ValueError, SyntaxError):
        return []


def _expand_parameterized(base: str, decorator_text: str) -> list[str]:
    """
    Return expanded test names for *base* given the accumulated *decorator_text*.

    Falls back to ``[base]`` (the original name) if no expansions are parsed.
    """
    if "parameterized.expand" in decorator_text:
        suffixes = _parse_parameterized_expand(decorator_text)
        if suffixes:
            return [f"{base}_{s}" for s in suffixes]
    elif "parametrize" in decorator_text:
        ids = _parse_pytest_parametrize(decorator_text)
        if ids:
            return [f"{base}[{id_}]" for id_ in ids]
    return [base]


def _find_test_files_via_git(directory: str) -> list[Path] | None:
    """
    Use ``git ls-files`` to enumerate tracked (non-ignored) Python files in
    *directory*, then filter them to test files.  Returns ``None`` if git is
    unavailable or the directory is not inside a git repository, so callers
    can fall back to a plain recursive glob.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

    base = Path(directory)
    paths = [base / line for line in result.stdout.splitlines() if line]
    return [p for p in paths if p.is_file() and TEST_FILE_REGEX.search(p.name)]


def find_test_files(directory: str) -> list[Path]:
    """
    Find all test case files recursively in the specified directory.

    Respects ``.gitignore`` when inside a git repository (via ``git ls-files``).
    Falls back to a plain recursive glob when git is unavailable or the
    directory is not a git repo.
    """
    git_files = _find_test_files_via_git(directory)
    if git_files is not None:
        return git_files

    python_files = [path for path in Path(directory).rglob("*.py") if path.is_file()]
    return [path for path in python_files if TEST_FILE_REGEX.search(path.name)]


def find_test_methods(path: Path) -> list[str]:
    """
    Arguments
    ---------
    path:
        pathlib.Path instance to a test file.

    Returns
    --------
    A list of strings, containing fully qualified path to run a particular test case in pytest.
    Eg. ['mymodule/tests/test_my_viewset.py::MyViewSetTest::test_list_method', ...]

    Parameterized tests decorated with ``@parameterized.expand`` or
    ``@pytest.mark.parametrize`` are expanded into individual entries.
    """
    test_methods: list[str] = []

    with open(path, encoding="utf-8", errors="ignore") as test_file:
        current_class: str = ""
        pending_decorator: str | None = None  # accumulated decorator text
        paren_depth: int = 0  # remaining open parens in the decorator

        for line in test_file.readlines():
            stripped = line.strip()

            # --- continue accumulating a multi-line decorator ---
            if paren_depth > 0:
                pending_decorator = pending_decorator + " " + stripped  # type: ignore[operator]
                paren_depth += stripped.count("(") - stripped.count(")")
                continue

            # --- class definition ---
            if match := TEST_CLASS_REGEX.search(line):
                current_class = match.group(1)
                test_methods.append(f"{path}::{current_class}")
                pending_decorator = None
                continue

            # --- test method inside a class ---
            if match := TEST_CLASS_METHOD_REGEX.search(line):
                method_name = match.group(1)
                if pending_decorator is not None:
                    for name in _expand_parameterized(method_name, pending_decorator):
                        test_methods.append(f"{path}::{current_class}::{name}")
                    pending_decorator = None
                else:
                    test_methods.append(f"{path}::{current_class}::{method_name}")
                continue

            # --- top-level test function ---
            if match := TEST_FUNCTION_REGEX.search(line):
                method_name = match.group(1)
                if pending_decorator is not None:
                    for name in _expand_parameterized(method_name, pending_decorator):
                        test_methods.append(f"{path}::{name}")
                    pending_decorator = None
                else:
                    test_methods.append(f"{path}::{method_name}")
                continue

            # --- detect parameterized decorators ---
            if PARAMETERIZED_EXPAND_RE.search(line) or PYTEST_PARAMETRIZE_RE.search(line):
                pending_decorator = stripped
                paren_depth = stripped.count("(") - stripped.count(")")
                continue

            # --- reset pending decorator on non-decorator, non-blank lines ---
            if stripped and not stripped.startswith("@") and not stripped.startswith("#"):
                pending_decorator = None

    return test_methods


def main():
    """
    Entry point for CLI.
    """
    paths = find_test_files(".")
    methods = []
    for path in paths:
        methods.extend(find_test_methods(path))

    for method in methods:
        print(method)


if __name__ == "__main__":
    main()
