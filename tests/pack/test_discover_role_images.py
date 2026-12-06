"""Exercise registry discovery without downloading images or reaching the network."""

from __future__ import annotations

import json
import runpy
import subprocess
from pathlib import Path

import pytest

DISCOVERY = Path(__file__).resolve().parents[2] / "pack" / "discover_role_images.py"
VLLM = "vllm/vllm-router"
SGLANG = "lmsysorg/sgl-router"
MOTOR = "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor"
IMAGE_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
INDEX = "application/vnd.oci.image.index.v1+json"
AMD64 = "sha256:" + "a" * 64
ARM64 = "sha256:" + "b" * 64
INDEX_DIGEST = "sha256:" + "c" * 64
ATTESTATION = "sha256:" + "d" * 64


def _registry(*, tags, objects, configs=None, failures=()):
    commands = {
        **{
            ("ls", repository): "\n".join(values) for repository, values in tags.items()
        },
        **{
            ("digest", f"{repository}:{tag}"): digest
            for repository, tag, digest, _ in objects
        },
        **{
            ("manifest", f"{repository}@{digest}"): json.dumps(manifest)
            for repository, _, digest, manifest in objects
        },
        **{
            ("config", f"{repository}@{digest}"): json.dumps(config)
            for (repository, digest), config in (configs or {}).items()
        },
    }

    def crane(*command):
        if command in failures:
            raise subprocess.CalledProcessError(1, command)
        return commands[command]

    return crane


def _discover(*, source=None, **registry):
    crane = _registry(**registry)
    return runpy.run_path(str(DISCOVERY))["discover"](crane, source=source)


def _index(*platforms):
    return {
        "schemaVersion": 2,
        "mediaType": INDEX,
        "manifests": [
            {
                "mediaType": IMAGE_MANIFEST,
                "platform": {"os": os, "architecture": architecture},
                "digest": digest,
            }
            for os, architecture, digest in platforms
        ],
    }


def _single():
    return {"schemaVersion": 2, "mediaType": IMAGE_MANIFEST}


def _candidate(version, arch, digest, repository=VLLM):
    return {
        "image": f"{repository}:v{version}",
        "release": version,
        "platform": f"linux/{arch}",
        "manifest_digest": digest,
        "index_digest": INDEX_DIGEST,
    }


def _catalog_row(source, version, arch, digest, repository=VLLM):
    return {
        "backend": "cpu",
        "backend_version": "",
        "original_backend_version": "",
        "backend_variant": "",
        "service": source,
        "service_version": version,
        "platform": f"linux/{arch}",
        "docker_image": f"{repository}:v{version}",
        "deprecated": False,
        "image_manifest_digest": digest,
        "image_index_digest": INDEX_DIGEST,
    }


def test_select_newest_verified_release_for_each_platform():
    select = runpy.run_path(str(DISCOVERY))["find_verified_routers"]
    crane = _registry(
        tags={VLLM: ["v0.1.16", "v0.1.17", "v0.1.18", "v0.1.19rc1"]},
        objects=[
            (VLLM, "v0.1.17", ARM64, _index(("linux", "arm64", ARM64))),
            (VLLM, "v0.1.18", AMD64, _index(("linux", "amd64", AMD64))),
        ],
    )
    for arch, expected in (("amd64", "0.1.18"), ("arm64", "0.1.17")):
        assert select(
            crane,
            [],
            source="vllm-router",
            platform=f"linux/{arch}",
            verify=lambda candidate: {"version": candidate["release"]},
        )["verified"] == [{"version": expected}]

    # All tags are already covered; only the registry tag list is needed.
    assert (
        select(
            _registry(tags={VLLM: ["v0.1.16", "v0.1.17", "v0.1.18"]}, objects=[]),
            [_catalog_row("vllm-router", "0.1.18", "amd64", AMD64)],
            source="vllm-router",
            platform="linux/amd64",
            verify=lambda _: pytest.fail("a published version should not be rechecked"),
        )["verified"]
        == []
    )


def test_vllm_waits_for_the_unsuffixed_release_tag():
    select = runpy.run_path(str(DISCOVERY))["find_verified_routers"]
    existing = [_catalog_row("vllm-router", "0.1.17", "amd64", AMD64)]
    kwargs = {"source": "vllm-router", "platform": "linux/amd64"}

    def verify(candidate):
        assert candidate["image"] == f"{VLLM}:v0.1.18"
        return {"image": candidate["image"]}

    alias_only = _registry(tags={VLLM: ["v0.1.18-x86_64"]}, objects=[])
    assert select(alias_only, existing, verify=verify, **kwargs)["verified"] == []
    with pytest.raises(ValueError, match=r"No verified vllm-router 0\.1\.18"):
        select(alias_only, existing, verify=verify, exact_version="0.1.18", **kwargs)
    canonical = _registry(
        tags={VLLM: ["0.1.18", "v0.1.18-x86_64", "v0.1.18"]},
        objects=[(VLLM, "v0.1.18", INDEX_DIGEST, _index(("linux", "amd64", AMD64)))],
    )
    assert select(canonical, existing, verify=verify, **kwargs)["verified"] == [
        {"image": f"{VLLM}:v0.1.18"},
    ]


def test_rejected_platform_keeps_older_verified_release(capsys):
    select = runpy.run_path(str(DISCOVERY))["find_verified_routers"]
    crane = _registry(
        tags={VLLM: ["v0.1.16", "v0.1.17", "v0.1.18", "v0.1.19"]},
        objects=[
            (VLLM, "v0.1.19", ATTESTATION, {"schemaVersion": 1}),
            *[
                (VLLM, tag, INDEX_DIGEST, _index(("linux", "arm64", ARM64)))
                for tag in ("v0.1.17", "v0.1.18")
            ],
        ],
    )

    def verify(candidate):
        if candidate["release"] == "0.1.18":
            msg = "missing --epd-config"
            raise ValueError(msg)
        return {"version": candidate["release"]}

    kwargs = {"source": "vllm-router", "platform": "linux/arm64", "verify": verify}
    assert select(crane, [], **kwargs)["verified"] == [{"version": "0.1.17"}]
    errors = capsys.readouterr().err
    assert f"{VLLM}:v0.1.19" in errors
    assert "missing --epd-config" in errors
    with pytest.raises(ValueError, match=r"No verified vllm-router 0\.1\.18"):
        select(crane, [], exact_version="0.1.18", **kwargs)


def test_merge_preserves_other_catalog_rows_and_is_idempotent(tmp_path):
    merge = runpy.run_path(str(DISCOVERY))["merge_catalog"]
    target = tmp_path / "runner.py.json"
    engine = {
        "backend": "cuda",
        "service": "vllm",
        "bundles": [{"name": "vllm-router"}],
    }
    manual = _catalog_row("vllm-router", "0.1.17", "arm64", ARM64)
    manual["role_image"] = {
        "programs": [
            {
                "name": "vLLM Router",
                "version": "0.1.17",
                "entrypoint": ["/usr/local/bin/vllm-router"],
            },
        ],
    }
    sglang = _catalog_row("sgl-router", "0.1.0", "amd64", AMD64, SGLANG)
    target.write_text(json.dumps([engine, manual, sglang]))
    amd64 = _catalog_row("vllm-router", "0.1.18", "amd64", AMD64)
    overwritten = _catalog_row("vllm-router", "0.1.17", "arm64", INDEX_DIGEST)

    assert merge(target, "vllm-router", [amd64, overwritten]) == 1
    assert json.loads(target.read_text()) == [engine, manual, amd64, sglang]
    merged = target.read_bytes()
    assert merge(target, "vllm-router", [amd64]) == 0
    assert target.read_bytes() == merged
    with pytest.raises(ValueError, match="Invalid vllm-router"):
        merge(target, "vllm-router", [sglang])
    alias = {**amd64, "docker_image": f"{VLLM}:v0.1.18-x86_64"}
    with pytest.raises(ValueError, match="Invalid vllm-router"):
        merge(target, "vllm-router", [alias])
    assert target.read_bytes() == merged


@pytest.mark.parametrize(
    "source, repository, version, missing",
    [
        ("vllm-router", VLLM, "0.1.18", "--epd-config"),
        ("sgl-router", SGLANG, "0.1.0", "--tokenizer-path"),
    ],
)
def test_native_router_verification_runs_exact_digest_without_network(
    monkeypatch,
    source,
    repository,
    version,
    missing,
):
    module = runpy.run_path(str(DISCOVERY))
    verify = module["verify_router"]
    flags = sorted(module["ROUTER_FLAGS"][source])
    reference = f"{repository}@{ARM64}"
    calls = []
    platform = "linux/arm64"

    def run(command, **_):
        calls.append(command)
        if command[-1] == "--version":
            output = f"{source} {version}\n"
        elif command[-1] == "--help":
            output = "\n".join(flags)
        elif command[1:3] == ["image", "inspect"]:
            output = f"{platform}\n"
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    candidate = _candidate(version, "arm64", ARM64, repository)

    assert verify("docker", source, candidate) == _catalog_row(
        source,
        version,
        "arm64",
        ARM64,
        repository,
    )
    assert calls[0] == ["docker", "pull", "--platform", "linux/arm64", reference]
    for command in calls[2:]:
        assert reference in command
        assert "--network=none" in command
        assert "--read-only" in command
        assert "--cap-drop=ALL" in command
    help_prefix = (
        ["--prefill", "http://127.0.0.1:19001"] if source == "vllm-router" else []
    )
    assert calls[3][calls[3].index(reference) + 1 :] == [*help_prefix, "--help"]

    flags.remove(missing)
    with pytest.raises(ValueError, match=missing):
        verify("docker", source, candidate)

    platform = "linux/amd64"
    with pytest.raises(ValueError, match="expected linux/arm64"):
        verify("docker", source, candidate)


@pytest.mark.parametrize(
    "source, repository, tag",
    [
        ("vllm-router", VLLM, "v0.1.18"),
        ("sgl-router", SGLANG, "v0.1.0"),
        ("mindie-motor", MOTOR, "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"),
    ],
)
def test_each_source_is_discovered_without_access_to_other_registries(
    source,
    repository,
    tag,
):
    result = _discover(
        tags={repository: [tag]},
        objects=[(repository, tag, INDEX_DIGEST, _index(("linux", "arm64", ARM64)))],
        source=source,
    )

    [candidate] = result["candidates"]
    assert candidate["image"] == f"{repository}:{tag}"
    assert candidate["manifest_digest"] == ARM64


def test_architecture_aliases_share_one_release_without_inventing_an_architecture():
    result = _discover(
        tags={VLLM: ["v0.1.18-x86_64", "latest"], SGLANG: [], MOTOR: []},
        objects=[(VLLM, "v0.1.18-x86_64", AMD64, _single())],
        configs={(VLLM, AMD64): {"os": "linux", "architecture": "amd64"}},
    )

    assert result == {
        "schema_version": 1,
        "candidates": [
            {
                "image": f"{VLLM}:v0.1.18-x86_64",
                "release": "0.1.18",
                "platform": "linux/amd64",
                "manifest_digest": AMD64,
            },
        ],
    }


def test_later_architecture_is_recorded_for_the_same_router_release():
    result = _discover(
        tags={VLLM: ["v0.1.18-x86_64", "v0.1.18-aarch64"], SGLANG: [], MOTOR: []},
        objects=[
            (VLLM, "v0.1.18-x86_64", AMD64, _single()),
            (VLLM, "v0.1.18-aarch64", ARM64, _single()),
        ],
        configs={
            (VLLM, AMD64): {"os": "linux", "architecture": "amd64"},
            (VLLM, ARM64): {"os": "linux", "architecture": "arm64"},
        },
    )

    assert {
        (entry["release"], entry["platform"], entry["manifest_digest"])
        for entry in result["candidates"]
    } == {("0.1.18", "linux/amd64", AMD64), ("0.1.18", "linux/arm64", ARM64)}


def test_duplicate_aliases_keep_the_index_and_skip_attestations():
    index = _index(
        ("linux", "amd64", AMD64),
        ("linux", "arm64", ARM64),
        ("linux", "amd64", ATTESTATION),
    )
    index["manifests"][-1]["annotations"] = {
        "vnd.docker.reference.type": "attestation-manifest",
    }
    objects = [
        (SGLANG, "v0.1.0-arm64", ARM64, _single()),
        (SGLANG, "v0.1.0", INDEX_DIGEST, index),
    ]
    tags = ["v0.1.0-arm64", "nightly", "v0.1.0", "v0.1.0"]
    configs = {(SGLANG, ARM64): {"os": "linux", "architecture": "arm64"}}
    result = _discover(
        tags={SGLANG: tags, VLLM: [], MOTOR: []},
        objects=objects,
        configs=configs,
    )

    assert [
        (
            entry["image"],
            entry["platform"],
            entry["manifest_digest"],
            entry["index_digest"],
        )
        for entry in result["candidates"]
    ] == [
        (f"{SGLANG}:v0.1.0", "linux/amd64", AMD64, INDEX_DIGEST),
        (f"{SGLANG}:v0.1.0", "linux/arm64", ARM64, INDEX_DIGEST),
    ]
    assert result == _discover(
        tags={SGLANG: list(reversed(tags)), VLLM: [], MOTOR: []},
        objects=objects,
        configs=configs,
    )


def test_canonical_tag_takes_precedence_over_the_unprefixed_alias():
    manifest = _index(("linux", "amd64", AMD64))
    result = _discover(
        tags={VLLM: ["0.1.18", "v0.1.18"]},
        objects=[(VLLM, tag, INDEX_DIGEST, manifest) for tag in ("0.1.18", "v0.1.18")],
        source="vllm-router",
    )

    assert [row["image"] for row in result["candidates"]] == [f"{VLLM}:v0.1.18"]


def test_discovery_skips_broken_tags_and_reads_oci_manifest_without_media_type(
    capsys,
):
    manifest = _index(("linux", "amd64", AMD64))
    del manifest["mediaType"]
    result = _discover(
        tags={VLLM: ["v0.1.17", "v0.1.18"]},
        objects=[
            (VLLM, "v0.1.17", ARM64, {"schemaVersion": 2, "mediaType": "bad/type"}),
            (VLLM, "v0.1.18", INDEX_DIGEST, manifest),
        ],
        source="vllm-router",
    )

    assert [row["image"] for row in result["candidates"]] == [f"{VLLM}:v0.1.18"]
    assert f"{VLLM}:v0.1.17" in capsys.readouterr().err


def test_oci_platform_manifest_does_not_require_media_type():
    result = _discover(
        tags={VLLM: ["v0.1.18"]},
        objects=[
            (VLLM, "v0.1.18", AMD64, {"schemaVersion": 2, "config": {}, "layers": []}),
        ],
        configs={(VLLM, AMD64): {"os": "linux", "architecture": "amd64"}},
        source="vllm-router",
    )
    assert result["candidates"] == [
        {
            "image": f"{VLLM}:v0.1.18",
            "release": "0.1.18",
            "platform": "linux/amd64",
            "manifest_digest": AMD64,
        },
    ]


def test_motor_variants_keep_the_complete_tag_and_packaging_metadata():
    vllm = "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    sglang = "3.3.0b1-sglang0.5.21-a3-openeuler24.03-py3.12"
    result = _discover(
        tags={
            VLLM: [],
            SGLANG: [],
            MOTOR: [
                vllm,
                "",
                sglang,
                "vllm_ascend_deepseek_v4.1_flash-a2-ubuntu22.04-py3.12",
            ],
        },
        objects=[
            (MOTOR, tag, INDEX_DIGEST, _index(("linux", "arm64", ARM64)))
            for tag in (vllm, sglang)
        ],
    )

    assert [
        (entry["image"], entry["release"], entry["motor"])
        for entry in result["candidates"]
    ] == [
        (
            f"{MOTOR}:{sglang}",
            "3.3.0b1",
            {
                "engine": "sglang",
                "engine_version": "0.5.21",
                "chip": "a3",
                "os": "openeuler24.03",
                "python": "3.12",
            },
        ),
        (
            f"{MOTOR}:{vllm}",
            "3.3.0b1",
            {
                "engine": "vllm-ascend",
                "engine_version": "0.32.0rc1",
                "chip": "a2",
                "os": "ubuntu22.04",
                "python": "3.12",
            },
        ),
    ]


def test_architecture_suffix_conflicting_with_image_platform_is_skipped(capsys):
    result = _discover(
        tags={VLLM: ["v0.1.18-arm64"], SGLANG: [], MOTOR: []},
        objects=[(VLLM, "v0.1.18-arm64", AMD64, _single())],
        configs={(VLLM, AMD64): {"os": "linux", "architecture": "amd64"}},
    )

    assert result["candidates"] == []
    assert "architecture suffix" in capsys.readouterr().err


def test_oci_platform_variants_normalize_only_defaults_and_skip_non_defaults():
    v3_digest = "sha256:" + "e" * 64
    v7_digest = "sha256:" + "f" * 64
    index = {
        "schemaVersion": 2,
        "mediaType": INDEX,
        "manifests": [
            {
                "mediaType": IMAGE_MANIFEST,
                "platform": {"os": "linux", "architecture": "amd64", "variant": "v1"},
                "digest": AMD64,
            },
            {
                "mediaType": IMAGE_MANIFEST,
                "platform": {"os": "linux", "architecture": "amd64", "variant": "v3"},
                "digest": v3_digest,
            },
            {
                "mediaType": IMAGE_MANIFEST,
                "platform": {"os": "linux", "architecture": "arm64", "variant": "v8"},
                "digest": ARM64,
            },
            {
                "mediaType": IMAGE_MANIFEST,
                "platform": {"os": "linux", "architecture": "arm", "variant": "v7"},
                "digest": v7_digest,
            },
        ],
    }
    result = _discover(
        tags={VLLM: ["v0.1.18", "v0.1.17"]},
        objects=[
            (VLLM, "v0.1.18", INDEX_DIGEST, index),
            (VLLM, "v0.1.17", v3_digest, _single()),
        ],
        configs={
            (VLLM, v3_digest): {
                "os": "linux",
                "architecture": "amd64",
                "variant": "v3",
            },
        },
        source="vllm-router",
    )

    assert [
        (entry["image"], entry["platform"], entry["manifest_digest"])
        for entry in result["candidates"]
    ] == [
        (f"{VLLM}:v0.1.18", "linux/amd64", AMD64),
        (f"{VLLM}:v0.1.18", "linux/arm64", ARM64),
    ]


@pytest.mark.parametrize(
    "expected_arch, inspect_output, accepted",
    [
        ("arm64", "linux/arm64/v8", True),
        ("amd64", "linux/amd64/v1", True),
        ("amd64", "linux/amd64/v3", False),
        ("arm64", "linux/arm/v7", False),
    ],
)
def test_verify_router_normalizes_default_variants_and_rejects_others(
    monkeypatch,
    expected_arch,
    inspect_output,
    accepted,
):
    module = runpy.run_path(str(DISCOVERY))
    verify = module["verify_router"]
    flags = sorted(module["ROUTER_FLAGS"]["vllm-router"])
    digest = ARM64 if expected_arch == "arm64" else AMD64

    def run(command, **_):
        if command[-1] == "--version":
            output = "vllm-router 0.1.18\n"
        elif command[-1] == "--help":
            output = "\n".join(flags)
        elif command[1:3] == ["image", "inspect"]:
            assert "{{if .Variant}}/{{.Variant}}{{end}}" in command[4]
            output = f"{inspect_output}\n"
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    candidate = _candidate("0.1.18", expected_arch, digest, VLLM)

    if accepted:
        row = verify("docker", "vllm-router", candidate)
        assert row["platform"] == f"linux/{expected_arch}"
    else:
        with pytest.raises(ValueError, match=inspect_output):
            verify("docker", "vllm-router", candidate)


def test_transient_registry_errors_fail_instead_of_returning_empty():
    module = runpy.run_path(str(DISCOVERY))
    motor_tag = "3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12"
    crane = _registry(
        tags={MOTOR: [motor_tag]},
        objects=[],
        failures={("digest", f"{MOTOR}:{motor_tag}")},
    )
    with pytest.raises(subprocess.CalledProcessError):
        module["discover"](crane, source="mindie-motor")

    router_crane = _registry(
        tags={VLLM: ["v0.1.17", "v0.1.18"]},
        objects=[(VLLM, "v0.1.17", INDEX_DIGEST, _index(("linux", "amd64", AMD64)))],
        failures={("digest", f"{VLLM}:v0.1.18")},
    )
    with pytest.raises(subprocess.CalledProcessError):
        module["find_verified_routers"](
            router_crane,
            [],
            source="vllm-router",
            platform="linux/amd64",
            verify=lambda candidate: {"version": candidate["release"]},
        )


def test_verify_router_distinguishes_pull_and_daemon_errors_from_incompatible_images(
    monkeypatch,
):
    module = runpy.run_path(str(DISCOVERY))
    verify = module["verify_router"]
    select = module["find_verified_routers"]
    candidate = _candidate("0.1.18", "amd64", AMD64, VLLM)

    # Transient docker pull failure propagates out of find_verified_routers.
    def fail_pull(command, **_):
        if command[1] == "pull":
            raise subprocess.CalledProcessError(1, command, stderr="429 Too Many Requests")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fail_pull)
    crane = _registry(
        tags={VLLM: ["v0.1.17", "v0.1.18"]},
        objects=[
            (VLLM, tag, INDEX_DIGEST, _index(("linux", "amd64", AMD64)))
            for tag in ("v0.1.17", "v0.1.18")
        ],
    )
    with pytest.raises(subprocess.CalledProcessError):
        select(
            crane,
            [],
            source="vllm-router",
            platform="linux/amd64",
            verify=lambda c: verify("docker", "vllm-router", c),
        )

    # Docker daemon error (exit 125) also propagates as transient.
    def fail_daemon(command, **_):
        if command[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(command, 0, stdout="linux/amd64\n", stderr="")
        if command[1] == "run":
            raise subprocess.CalledProcessError(125, command, stderr="daemon error")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fail_daemon)
    with pytest.raises(subprocess.CalledProcessError):
        verify("docker", "vllm-router", candidate)

    # Missing entrypoint in image (exit 127) is an incompatible-image rejection (ValueError).
    def missing_binary(command, **_):
        if command[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(command, 0, stdout="linux/amd64\n", stderr="")
        if command[1] == "run":
            raise subprocess.CalledProcessError(127, command, stderr="not found")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", missing_binary)
    with pytest.raises(ValueError, match="exit 127"):
        verify("docker", "vllm-router", candidate)


def test_cli_help_regex_matches_equals_syntax_and_rejects_prefix_false_matches(
    monkeypatch,
):
    module = runpy.run_path(str(DISCOVERY))
    verify = module["verify_router"]
    candidate = _candidate("0.1.18", "amd64", AMD64, VLLM)

    help_lines = [
        "  --host=<HOST>",
        "  -p, --port=<PORT>",
        "  --prometheus-host=<HOST>",
        "  --prometheus-port=<PORT>",
        "  --vllm-pd-disaggregation",
        "  --kv-connector=<CONN>",
        "  --decode=<URL>",
        "  --prefill-policy=<POLICY>",
        "  --decode-policy=<POLICY>",
        "  --epd-config=<PATH>",
        "  --enable-igw",
        "  --pd-kv-events",
    ]

    def run(command, **_):
        if command[-1] == "--version":
            output = "vllm-router 0.1.18\n"
        elif command[-1] == "--help":
            output = "\n".join(help_lines)
        elif command[1:3] == ["image", "inspect"]:
            output = "linux/amd64\n"
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert verify("docker", "vllm-router", candidate)["service_version"] == "0.1.18"

    # Removing --decode while keeping --decode-policy must fail (no prefix false-match).
    help_lines.remove("  --decode=<URL>")
    with pytest.raises(ValueError, match="--decode"):
        verify("docker", "vllm-router", candidate)


def test_merge_catalog_sorts_additions_newest_first_then_platform(tmp_path):
    merge = runpy.run_path(str(DISCOVERY))["merge_catalog"]
    target = tmp_path / "runner.py.json"
    target.write_text("[]", encoding="utf-8")

    rows = [
        _catalog_row("vllm-router", "0.1.9", "arm64", ARM64),
        _catalog_row("vllm-router", "0.1.10", "arm64", ARM64),
        _catalog_row("vllm-router", "0.1.9", "amd64", AMD64),
        _catalog_row("vllm-router", "0.1.10", "amd64", AMD64),
        _catalog_row("vllm-router", "0.1.18", "arm64", ARM64),
        _catalog_row("vllm-router", "0.1.18", "amd64", AMD64),
    ]
    assert merge(target, "vllm-router", rows) == 6
    merged = json.loads(target.read_text(encoding="utf-8"))
    assert [(r["service_version"], r["platform"]) for r in merged] == [
        ("0.1.18", "linux/amd64"),
        ("0.1.18", "linux/arm64"),
        ("0.1.10", "linux/amd64"),
        ("0.1.10", "linux/arm64"),
        ("0.1.9", "linux/amd64"),
        ("0.1.9", "linux/arm64"),
    ]


def test_validate_args_allows_prerelease_version_only_in_discovery_mode(monkeypatch):
    module = runpy.run_path(str(DISCOVERY))

    def parse(argv):
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--source", choices=module["SOURCES"])
        parser.add_argument("--platform", choices=sorted(module["PLATFORMS"]))
        parser.add_argument("--version")
        parser.add_argument("--workspace", type=Path, default=module["ROOT"])
        parser.add_argument("--require-native", action="store_true")
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--verify", action="store_true")
        group.add_argument("--publish-catalog", action="store_true")
        group.add_argument("--merge-catalog", nargs="+", type=Path)
        args = parser.parse_args(argv)
        module["_validate_args"](parser, args)
        return args

    # Discovery-only allows prereleases (e.g. MindIE-Motor beta, Router rc).
    assert parse(["--source", "mindie-motor", "--version", "3.3.0b1"]).version == "3.3.0b1"
    assert parse(["--source", "vllm-router", "--version", "0.1.19rc1"]).version == "0.1.19rc1"
    assert parse(["--source", "vllm-router", "--version", "0.1.18"]).version == "0.1.18"

    # Invalid version rejected even in discovery-only mode.
    with pytest.raises(SystemExit):
        parse(["--source", "vllm-router", "--version", "latest"])

    # Verify / publish-catalog still require a stable release.
    for flag in ("--verify", "--publish-catalog"):
        with pytest.raises(SystemExit):
            parse(
                [
                    "--source",
                    "vllm-router",
                    "--platform",
                    "linux/amd64",
                    flag,
                    "--version",
                    "0.1.19rc1",
                ],
            )
        assert (
            parse(
                [
                    "--source",
                    "vllm-router",
                    "--platform",
                    "linux/amd64",
                    flag,
                    "--version",
                    "0.1.18",
                ],
            ).version
            == "0.1.18"
        )
