from __future__ import annotations

import argparse
import json
import subprocess

from gpustack_runner.cmds.images import (
    CopyImagesSubCommand,
    ListImagesSubCommand,
    SaveImagesSubCommand,
    _resolve_source_image,
    list_images,
)


def test_list_images_includes_role_images_by_default():
    images = list_images()
    by_name = {img.name: img for img in images}

    vllm_router = next(name for name in by_name if name.startswith("vllm/vllm-router:"))
    sgl_router = next(name for name in by_name if name.startswith("lmsysorg/sgl-router:"))
    mindie_motor = next(
        name
        for name in by_name
        if name.startswith("swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor:")
    )

    assert set(by_name[vllm_router].platforms) == {"linux/amd64", "linux/arm64"}
    assert set(by_name[sgl_router].platforms) == {"linux/amd64", "linux/arm64"}
    assert by_name[mindie_motor].platforms == ["linux/arm64"]

    # Opt-out excludes standalone role images.
    without_roles = {img.name for img in list_images(include_role_images=False)}
    assert vllm_router not in without_roles
    assert sgl_router not in without_roles
    assert mindie_motor not in without_roles

    # Platform filtering keeps only role images supporting that platform.
    amd64_names = {img.name for img in list_images(platform="linux/amd64")}
    assert vllm_router in amd64_names
    assert sgl_router in amd64_names
    assert mindie_motor not in amd64_names

    arm64_names = {img.name for img in list_images(platform="linux/arm64")}
    assert {vllm_router, sgl_router, mindie_motor}.issubset(arm64_names)

    # Backend and service filters isolate role images cleanly.
    cpu_names = {img.name for img in list_images(backend="cpu")}
    assert cpu_names == {vllm_router, sgl_router, mindie_motor}
    assert {img.name for img in list_images(service="vllm-router")} == {vllm_router}
    assert {img.name for img in list_images(service="sgl-router")} == {sgl_router}
    assert {img.name for img in list_images(service="mindie-motor")} == {mindie_motor}

    # Accelerator backend filters do not pull in unrelated CPU role images.
    cuda_names = {img.name for img in list_images(backend="cuda")}
    assert vllm_router not in cuda_names
    assert mindie_motor not in cuda_names


def test_resolve_source_image_preserves_explicit_registry():
    motor = "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor:3.3.0b1"
    router = "vllm/vllm-router:v0.1.17"
    runner = "gpustack/runner:cuda13.0-vllm0.29.0"

    assert (
        _resolve_source_image(motor, source="docker.io", source_namespace=None)
        == motor
    )
    assert (
        _resolve_source_image(router, source="docker.io", source_namespace=None)
        == f"docker.io/{router}"
    )
    assert (
        _resolve_source_image(runner, source="docker.io", source_namespace=None)
        == f"docker.io/{runner}"
    )
    assert (
        _resolve_source_image(
            motor,
            source="mirror.internal",
            source_namespace="airgap",
        )
        == "mirror.internal/airgap/mindie-motor:3.3.0b1"
    )


def test_cli_list_images_supports_cpu_and_role_services(capsys):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    ListImagesSubCommand.register(subparsers)

    args = parser.parse_args(["list-images", "--backend", "cpu", "--format", "json"])
    ListImagesSubCommand(args).run()
    payload = json.loads(capsys.readouterr().out)
    names = {item["name"] for item in payload}
    assert any(n.startswith("vllm/vllm-router:") for n in names)
    assert any(n.startswith("lmsysorg/sgl-router:") for n in names)
    assert any(
        n.startswith("swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor:")
        for n in names
    )


def test_cli_save_and_copy_images_handle_role_image_registries(monkeypatch, tmp_path):
    commands: list[list[str]] = []

    def fake_execute(title, description, command):
        commands.append(command)
        return subprocess.CompletedProcess(args=command, returncode=0)

    monkeypatch.setattr("gpustack_runner.cmds.images._ensure_required_tools", lambda: None)
    monkeypatch.setattr("gpustack_runner.cmds.images._execute_command", fake_execute)
    monkeypatch.setattr("gpustack_runner.cmds.images.time.sleep", lambda _: None)

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    SaveImagesSubCommand.register(subparsers)
    CopyImagesSubCommand.register(subparsers)

    save_args = parser.parse_args(
        [
            "save-images",
            "--backend",
            "cpu",
            "--platform",
            "linux/arm64",
            str(tmp_path),
        ],
    )
    SaveImagesSubCommand(save_args).run()

    saved_sources = [cmd[-2] for cmd in commands]
    assert any(
        src.startswith("docker://docker.io/vllm/vllm-router:")
        for src in saved_sources
    )
    assert any(
        src.startswith(
            "docker://swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor:",
        )
        for src in saved_sources
    )
    assert not any("docker.io/swr.cn-south-1" in src for src in saved_sources)

    commands.clear()
    copy_args = parser.parse_args(
        [
            "copy-images",
            "--backend",
            "cpu",
            "--platform",
            "linux/arm64",
            "--destination",
            "registry.local:5000",
            "--destination-namespace",
            "airgap",
        ],
    )
    CopyImagesSubCommand(copy_args).run()

    copied_pairs = [(cmd[-2], cmd[-1]) for cmd in commands]
    assert any(
        src.startswith("docker://docker.io/vllm/vllm-router:")
        and dst.startswith("docker://registry.local:5000/airgap/vllm-router:")
        for src, dst in copied_pairs
    )
    assert any(
        src.startswith(
            "docker://swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor:",
        )
        and dst.startswith("docker://registry.local:5000/airgap/mindie-motor:")
        for src, dst in copied_pairs
    )
