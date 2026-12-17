"""The Colab notebook's setup logic, run locally (no Colab needed).

The helper cell (tagged "helpers") is plain Python: it is executed here and its
install_repo()/run() are tested against zips shaped like the ones users upload.
"""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab_quickstart.ipynb"


def code_cells() -> list[dict]:
    return [c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]


@pytest.fixture(scope="module")
def nb() -> dict:
    """Namespace produced by running the helper cell."""
    helper = [c for c in code_cells() if "helpers" in c["metadata"].get("tags", [])]
    assert len(helper) == 1
    ns: dict = {}
    exec("".join(helper[0]["source"]), ns)
    return ns


def make_repo(root: Path, required) -> None:
    for rel in required:
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"# {rel}\n")


def zip_tree(src: Path, zip_path: Path, prefix: str) -> Path:
    """Zip `src` with every entry under `prefix` ("" = no top-level folder)."""
    with zipfile.ZipFile(zip_path, "w") as z:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                z.write(f, prefix + f.relative_to(src).as_posix())
    return zip_path


def test_every_code_cell_is_valid_python():
    """No IPython magics or `!` lines: every step goes through run(), which fails loudly."""
    for cell in code_cells():
        ast.parse("".join(cell["source"]))


@pytest.mark.parametrize("prefix", ["qs/", ""], ids=["top-level-folder", "no-top-level-folder"])
def test_install_repo_puts_the_repo_root_in_place(nb, tmp_path, prefix):
    src = tmp_path / "src_repo"
    make_repo(src, nb["REQUIRED"])
    archive = zip_tree(src, tmp_path / "qs.zip", prefix)
    repo = nb["install_repo"](archive, tmp_path / "content" / "qs", tmp_path / "content" / "_unzip")
    # The bug this guards against: the benchmarks/ folder itself ending up as the repo.
    assert (repo / "CMakeLists.txt").is_file() and (repo / "src" / "state.cpp").is_file()
    assert (repo / "benchmarks" / "Makefile").is_file()
    assert nb["missing_files"](repo) == []
    assert not (tmp_path / "content" / "_unzip").exists()


def test_install_repo_replaces_a_broken_previous_copy(nb, tmp_path):
    repo = tmp_path / "content" / "qs"
    make_repo(repo, ["Makefile", "pytest.ini", "src/ghz_benchmark.py"])  # what the old bug left
    src = tmp_path / "src_repo"
    make_repo(src, nb["REQUIRED"])
    nb["install_repo"](zip_tree(src, tmp_path / "qs.zip", "qs/"), repo, tmp_path / "content" / "_unzip")
    assert nb["missing_files"](repo) == []
    assert not (repo / "pytest.ini").exists() and not (repo / "qs").exists()


def test_install_repo_rejects_a_zip_of_only_benchmarks(nb, tmp_path):
    src = tmp_path / "src_repo"
    make_repo(src, nb["REQUIRED"])
    archive = zip_tree(src / "benchmarks", tmp_path / "bench.zip", "benchmarks/")
    with pytest.raises(RuntimeError, match="whole repo"):
        nb["install_repo"](archive, tmp_path / "content" / "qs", tmp_path / "content" / "_unzip")
    assert not (tmp_path / "content" / "qs").exists()


def test_install_repo_rejects_a_zip_missing_core_files(nb, tmp_path):
    src = tmp_path / "src_repo"
    make_repo(src, [f for f in nb["REQUIRED"] if f != "bindings/bindings.cpp"])
    with pytest.raises(RuntimeError, match="bindings/bindings.cpp"):
        nb["install_repo"](zip_tree(src, tmp_path / "qs.zip", "qs/"), tmp_path / "qs",
                           tmp_path / "_unzip")


def test_run_streams_output_and_succeeds(nb, tmp_path, capsys):
    nb["run"]("echo hello", cwd=tmp_path)
    assert "hello" in capsys.readouterr().out


@pytest.mark.parametrize("cmd", ["exit 3", "false | tail -1"], ids=["plain", "hidden-by-pipe"])
def test_run_raises_on_failure(nb, tmp_path, cmd):
    """`make build | tail -20` must still fail when make fails (pipefail)."""
    with pytest.raises(RuntimeError, match="failed"):
        nb["run"](cmd, cwd=tmp_path)
