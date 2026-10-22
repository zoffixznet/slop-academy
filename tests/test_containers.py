"""The container image, the compose stack and the CI workflow keep their safety properties:
pinned images and actions, a non-root user, nothing published beyond localhost, and no local
config or data in the build context."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
SHA_RE = re.compile(r"@sha256:[0-9a-f]{64}$")


class ComposeLoader(yaml.SafeLoader):
    """Safe loader that understands compose's `!reset` merge tag."""


ComposeLoader.add_constructor("!reset", lambda loader, node: None)


def load_compose(name: str) -> dict:
    return yaml.load((ROOT / name).read_text(encoding="utf-8"), Loader=ComposeLoader)


def dockerfile_args() -> dict[str, str]:
    return dict(re.findall(r"^ARG (\w+)=(\S+)$", DOCKERFILE, re.MULTILINE))


def stages() -> list[str]:
    """The text of each build stage, in order."""
    return re.split(r"^FROM ", DOCKERFILE, flags=re.MULTILINE)[1:]


def test_base_images_are_pinned_by_digest():
    args = dockerfile_args()
    froms = re.findall(r"^FROM (\S+)", DOCKERFILE, re.MULTILINE)
    assert len(froms) >= 3, "expected a multi-stage build"
    for image in froms:
        ref = args.get(image.strip("${}"), image)
        assert SHA_RE.search(ref), f"FROM {image} is not pinned to a digest: {ref}"


def test_runtime_stage_runs_as_non_root_with_a_data_volume():
    runtime = stages()[-1]
    users = re.findall(r"^USER (\S+)", runtime, re.MULTILINE)
    assert users and users[-1] not in ("root", "0"), "the final stage must drop root"
    assert 'VOLUME ["/data"]' in runtime
    assert "SLOP_DATA_DIR=/data" in runtime
    assert 'ENTRYPOINT ["slop"]' in runtime
    assert 'CMD ["serve"]' in runtime


def test_build_context_is_an_allow_list_without_local_config_or_data():
    lines = [
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines[0] == "*", "the build context should start from nothing"
    allowed = {line[1:].rstrip("/") for line in lines if line.startswith("!")}
    assert not allowed & {".env", "slop.toml", "data", ".venv", ".git"}
    # Everything the image copies is let through.
    for src in re.findall(r"^COPY (?!--from)(.+) \S+$", DOCKERFILE, re.MULTILINE):
        for item in src.split():
            assert item.rstrip("/") in allowed, f"COPY {item} is excluded by .dockerignore"


@pytest.mark.parametrize("name", ["docker-compose.yml", "docker-compose.host-network.yml"])
def test_compose_publishes_ports_on_localhost_only(name):
    for service, spec in load_compose(name)["services"].items():
        for port in spec.get("ports") or []:
            assert str(port).startswith("127.0.0.1:"), f"{name}: {service} publishes {port}"


def test_compose_pins_service_images_and_reaches_ollama_on_the_host():
    services = load_compose("docker-compose.yml")["services"]
    assert set(services) == {"app", "qdrant", "phoenix"}
    for name in ("qdrant", "phoenix"):
        image = services[name]["image"]
        assert ":" in image and not image.endswith(":latest"), f"{name} image is not pinned"
    app = services["app"]
    assert "host.docker.internal:host-gateway" in app["extra_hosts"]
    assert "host.docker.internal" in app["environment"]["SLOP_OLLAMA_BASE_URL"]
    assert app["environment"]["SLOP_QDRANT_URL"] == "http://qdrant:6333"
    assert app["env_file"][0]["required"] is False


def test_host_network_override_keeps_the_app_on_loopback():
    app = load_compose("docker-compose.host-network.yml")["services"]["app"]
    assert app["network_mode"] == "host"
    assert app["ports"] is None  # !reset: host networking publishes nothing
    assert app["environment"]["SLOP_WEB_HOST"] == "127.0.0.1"


def test_ci_uses_pinned_official_actions_and_runs_lint_and_tests():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare `on` as true
    assert {"push", "pull_request"} <= set(triggers)
    uses = re.findall(r"uses: (\S+)(.*)", text)
    assert uses
    for action, comment in uses:
        owner, ref = action.split("/")[0], action.partition("@")[2]
        assert owner == "actions", f"{action} is not an official action"
        assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{action} is not pinned to a commit"
        assert re.search(r"# v\d+\.\d+\.\d+", comment), f"{action} lacks its version comment"
    runs = " ".join(
        step.get("run", "") for job in workflow["jobs"].values() for step in job["steps"]
    )
    assert "make lint" in runs and "make test" in runs
    assert "smoke" not in runs and "e2e" not in runs


def test_make_targets_exist():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("docker-build", "docker-up", "docker-down", "docker-ingest"):
        assert re.search(rf"^{target}:", makefile, re.MULTILINE), target
