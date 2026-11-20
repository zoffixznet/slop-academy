"""The supply-chain checks: each one fails on a planted fixture and passes on the repository."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import pickle
import struct
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from slop_academy import supply_chain as sc

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --- .pth files ------------------------------------------------------------------------------


def test_a_pth_file_with_an_import_line_is_a_finding(tmp_path):
    (tmp_path / "paths.pth").write_text("/opt/somewhere\n# import os is a comment\n")
    (tmp_path / "evil.pth").write_text("/opt/x\nimport os; os.system('true')\n")
    (tmp_path / "tab.pth").write_text("import\tsys\n")
    (tmp_path / "importlib_paths.pth").write_text("importlib_metadata_dir\n")
    found = sc.unexpected_pth([tmp_path], allowed={})
    assert sorted(f.name for f in found) == ["evil.pth", "tab.pth"]
    assert found[0].executable == ("import os; os.system('true')",)


def test_the_allow_list_matches_name_and_hash(tmp_path):
    body = b"import _virtualenv\n"
    (tmp_path / "_virtualenv.pth").write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    assert sc.unexpected_pth([tmp_path], allowed={"_virtualenv.pth": digest}) == []
    (tmp_path / "_virtualenv.pth").write_bytes(body + b"import os\n")
    assert [f.name for f in sc.unexpected_pth([tmp_path], allowed={"_virtualenv.pth": digest})] == [
        "_virtualenv.pth"
    ]


def test_a_binary_pth_file_is_a_finding(tmp_path):
    (tmp_path / "model.pth").write_bytes(b"PK\x03\x04\x00\x00binary")
    (found,) = sc.unexpected_pth([tmp_path], allowed={})
    assert found.binary


def test_this_environment_has_no_unexpected_pth_file():
    found = sc.unexpected_pth(sc.site_directories())
    assert found == [], [(f.path, f.sha256, f.executable) for f in found]


# --- pins ------------------------------------------------------------------------------------


def _repo(tmp_path: Path) -> Path:
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text(
        "jobs:\n  t:\n    steps:\n"
        "      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        "      - uses: actions/setup-python@v5\n"
        "      - uses: ./local-action\n"
        '      - run: pip install "uv==0.12.5"\n'
    )
    (tmp_path / "docker-compose.yml").write_text(
        "services:\n  app:\n    build: .\n    image: app:local\n"
        "  db:\n    image: qdrant/qdrant:v1.19.1\n    ports: !reset []\n"
    )
    (tmp_path / "Dockerfile").write_text(
        "ARG BASE=python:3.12-slim@sha256:" + "a" * 64 + "\nFROM ${BASE} AS build\nFROM build\n"
    )
    (tmp_path / "Makefile").write_text(
        "deps:\n\tcurl -LsSf https://example.com/install.sh | sh\n"
        "\tdocker run -d -v x:/data redis/redis-stack:7.4\n"
    )
    return tmp_path


def test_every_planted_unpinned_reference_is_found(tmp_path):
    found = {(p.kind, p.ref) for p in sc.unpinned(sc.scan_pins(_repo(tmp_path)), accepted={})}
    assert found == {
        ("action", "actions/setup-python@v5"),
        ("package", "uv==0.12.5"),
        ("image", "qdrant/qdrant:v1.19.1"),
        ("download", "https://example.com/install.sh"),
        ("image", "redis/redis-stack:7.4"),
    }


def _compose(tmp_path: Path, text: str) -> dict[str, str]:
    (tmp_path / "docker-compose.yml").write_text(text)
    return {p.ref: p.status for p in sc.scan_pins(tmp_path) if p.kind == "image"}


def test_a_reset_build_does_not_make_an_image_self_built(tmp_path):
    # `!reset` removes the build, so compose pulls the image by its tag: a finding.
    for build in ("!reset null", "!reset {context: .}", "!reset [x]"):
        status = _compose(
            tmp_path, f"services:\n  app:\n    build: {build}\n    image: evil/app:1\n"
        )
        assert status == {"evil/app:1": sc.UNPINNED}, build


def test_an_override_tag_is_read_as_its_value(tmp_path):
    status = _compose(
        tmp_path,
        "services:\n  app:\n    build: !override\n      context: .\n"
        "    image: !override app:local\n"
        "  db:\n    image: !override qdrant/qdrant:v1.19.1\n",
    )
    assert status == {"app:local": sc.SELF_BUILT, "qdrant/qdrant:v1.19.1": sc.UNPINNED}


def test_a_reset_image_is_not_a_pulled_reference(tmp_path):
    status = _compose(tmp_path, "services:\n  db:\n    image: !reset null\n    ports: !reset []\n")
    assert status == {}


def test_a_compose_file_cannot_construct_python_objects(tmp_path):
    marker = tmp_path / "ran"
    text = f"services: !!python/object/apply:os.system ['touch {marker}']\n"
    with pytest.raises(yaml.constructor.ConstructorError):
        _compose(tmp_path, text)
    assert not marker.exists()


def test_pinned_self_built_and_local_references_pass(tmp_path):
    pins = sc.scan_pins(_repo(tmp_path))
    status = {p.ref: p.status for p in pins}
    assert status["actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"] == sc.IMMUTABLE
    assert status["./local-action"] == sc.LOCAL
    assert status["app:local"] == sc.SELF_BUILT
    assert status["build"] == sc.LOCAL
    assert status["python:3.12-slim@sha256:" + "a" * 64] == sc.IMMUTABLE


def test_a_download_checked_by_hash_is_pinned(tmp_path):
    (tmp_path / "Makefile").write_text(
        'deps:\n\tcurl -o i.sh https://example.com/1.0/i.sh && echo "abc  i.sh" '
        "| shasum -a 256 -c - && sh i.sh\n"
    )
    (pin,) = sc.scan_pins(tmp_path)
    assert (pin.kind, pin.status) == ("download", sc.IMMUTABLE)


def test_the_repository_pins_everything_it_pulls():
    pins = sc.scan_pins(ROOT)
    assert sc.unpinned(pins) == []
    assert {p.kind for p in pins} >= {"action", "image", "download", "package"}
    assert all(reason for reason in sc.ACCEPTED_UNPINNED.values())


# --- weight formats --------------------------------------------------------------------------


class _Trap:
    """Unpickling this calls Path.touch on the marker: the proof that something loaded it."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (pathlib.Path.touch, (self.marker,))


def _safetensors(path: Path) -> Path:
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)
    return path


def test_formats_are_read_from_the_bytes(tmp_path):
    assert sc.weight_format(_safetensors(tmp_path / "a.bin")) == "safetensors"
    (tmp_path / "b.bin").write_bytes(b"GGUF\x03\x00\x00\x00rest")
    assert sc.weight_format(tmp_path / "b.bin") == "gguf"
    (tmp_path / "c.bin").write_bytes(b"\x08\x07\x12\x07pytorch")
    assert sc.weight_format(tmp_path / "c.bin") == "onnx"
    (tmp_path / "d.bin").write_bytes(b"hello")
    assert sc.weight_format(tmp_path / "d.bin") == "unknown"
    assert sc.check_weights(tmp_path / "a.bin") == "safetensors"


def test_a_pickle_is_refused_without_being_unpickled(tmp_path):
    marker = tmp_path / "marker"
    weights = tmp_path / "model.safetensors"  # the name lies; the bytes do not
    weights.write_bytes(pickle.dumps(_Trap(marker), protocol=4))
    assert sc.weight_format(weights) == "pickle"
    with pytest.raises(sc.UnsafeWeights, match="pickle"):
        sc.check_weights(weights)
    assert not marker.exists()


def test_a_pytorch_zip_checkpoint_is_refused_without_being_unpickled(tmp_path):
    marker = tmp_path / "marker"
    weights = tmp_path / "model.pth"
    with zipfile.ZipFile(weights, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(_Trap(marker), protocol=2))
        zf.writestr("archive/data/0", b"\x00" * 8)
    with pytest.raises(sc.UnsafeWeights, match="pytorch-pickle"):
        sc.check_weights(weights)
    assert not marker.exists()


def test_an_unrecognised_file_is_refused(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(sc.UnsafeWeights, match="unrecognised"):
        sc.check_weights(tmp_path / "x.bin")


# --- the model table -------------------------------------------------------------------------


class _FakeOllama:
    def tags(self):
        return [
            {
                "name": "slop-chat:latest",
                "digest": "d" * 64,
                "size": 2_500_000_000,
                "details": {
                    "format": "gguf",
                    "family": "qwen3",
                    "parameter_size": "4.0B",
                    "quantization_level": "Q4_K_M",
                },
            },
            {"name": "qwen3:4b-instruct", "digest": "b" * 64, "details": {}},
        ]

    def show(self, model):
        assert model == "slop-chat:latest"
        return {
            "license": "\n Apache License\n Version 2.0, January 2004\n",
            "modelfile": "# comment\nFROM /root/.ollama/models/blobs/sha256-" + "e" * 64 + "\n",
        }


def test_ollama_rows_name_digest_weights_and_licence():
    rows = sc.ollama_rows(_FakeOllama(), {"slop-chat": "qwen3:4b-instruct", "slop-gone": "x:1b"})
    chat, gone = rows
    assert chat["digest"] == "d" * 64 and chat["base_digest"] == "b" * 64
    assert chat["weights"] == "e" * 64
    assert (chat["format"], chat["quantization"], chat["licence"]) == (
        "gguf",
        "Q4_K_M",
        "Apache-2.0",
    )
    assert gone["note"] == "not pulled" and gone["digest"] is None


def test_every_modelfile_names_its_base():
    bases = sc.modelfile_bases(ROOT)
    assert set(bases) == {
        p.name.removesuffix(".Modelfile") for p in (ROOT / "ollama").glob("*.Modelfile")
    }
    assert all(bases.values())


def test_the_model_table_check_finds_a_moved_tag():
    table = _script("model_table")
    rows = sc.ollama_rows(_FakeOllama(), {"slop-chat": "qwen3:4b-instruct"})
    text = table.markdown(rows)
    assert table.differences(table.recorded_digests(text), rows) == []
    moved = text.replace("d" * 12, "f" * 12, 1)
    assert table.differences(table.recorded_digests(moved), rows) == [
        f"slop-chat: recorded {'f' * 12}, server has {'d' * 12}"
    ]


def test_the_model_card_check_traces_each_number_to_its_run(tmp_path):
    card_script = _script("model_card")
    run = tmp_path / "20260101-000000-chain-golden"
    run.mkdir()
    summary = {"hit@5": 0.8889, "intervals": {"hit@5": [0.8283, 0.9495]}, "n": {"hit@5": 99}}
    (run / "report.json").write_text(json.dumps({"summary": summary}))
    (run / "report.md").write_text("| chain | 0.89 [0.83, 0.95] |\n")
    (run / "experiment.json").write_text(
        json.dumps(
            {"name": "x", "git": {"commit": "c" * 40}, "datasets": [{"name": "g", "sha": "s"}]}
        )
    )
    (row,) = card_script.rows_for(run)
    assert card_script.check(row, tmp_path) == ([], 1)
    problems, _ = card_script.check(row.replace("0.89 [", "0.91 ["), tmp_path)
    assert problems and "card says" in problems[0]
    problems, _ = card_script.check(row.replace(run.name, "20990101-missing"), tmp_path)
    assert problems == [f"20990101-missing: run not found in {tmp_path}"]
