"""Discover upstream role images and publish verified standalone Routers."""

from __future__ import annotations

import argparse
import json
import platform as host_platform
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

SOURCES = {
    "vllm-router": "vllm/vllm-router",
    "sgl-router": "lmsysorg/sgl-router",
    "mindie-motor": "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor",
}
MOTOR_REPOSITORY = SOURCES["mindie-motor"]
ROUTER_FLAGS = {
    "vllm-router": {
        "--host",
        "--port",
        "--prometheus-host",
        "--prometheus-port",
        "--vllm-pd-disaggregation",
        "--kv-connector",
        "--decode",
        "--prefill-policy",
        "--decode-policy",
        "--epd-config",
        "--enable-igw",
        "--pd-kv-events",
    },
    "sgl-router": {
        "--host",
        "--port",
        "--model-id",
        "--worker-urls",
        "--no-tokenizer",
        "--tokenizer-path",
        "--chat-routing",
        "--policy",
        "--cache-affinity-min-matched-tokens",
    },
}
ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURES = {
    "amd64": "amd64",
    "x86_64": "amd64",
    "arm64": "arm64",
    "aarch64": "arm64",
}
PLATFORMS = {f"linux/{architecture}" for architecture in ARCHITECTURES.values()}
DEFAULT_PLATFORM_VARIANTS = {
    "linux/arm64/v8": "linux/arm64",
    "linux/amd64/v1": "linux/amd64",
}
STABLE_VERSION = r"[0-9]+\.[0-9]+\.[0-9]+"
VERSION = rf"{STABLE_VERSION}(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?"
ROUTER_TAG = re.compile(
    rf"v?(?P<release>{VERSION})(?:-(?P<arch>{'|'.join(ARCHITECTURES)}))?",
)
MOTOR_TAG = re.compile(
    rf"(?P<release>{VERSION})-(?P<engine>vllm_ascend|sglang)(?P<engine_version>{VERSION})"
    r"-(?P<chip>a[0-9]+)-(?P<os>[a-z]+[0-9]+\.[0-9]+)-py(?P<python>[0-9]+\.[0-9]+)",
)
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
INDEX_TYPES = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}
IMAGE_TYPES = {
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
}

Crane = Callable[..., str]
Candidate = dict[str, str | dict[str, str]]


class IncompatibleImageError(ValueError):
    """The inspected or probed image is incompatible with this catalog."""


@dataclass(frozen=True)
class ReleaseTag:
    name: str
    release: str
    architecture: str | None = None
    motor: dict[str, str] | None = None


def release_tags(crane: Crane, repository: str) -> list[ReleaseTag]:
    tags = set(crane("ls", repository).splitlines())
    pattern = MOTOR_TAG if repository == MOTOR_REPOSITORY else ROUTER_TAG
    releases = []
    for tag in sorted(tags):
        match = pattern.fullmatch(tag)
        if match is None:
            continue
        fields = match.groupdict()
        release = fields.pop("release")
        if repository == MOTOR_REPOSITORY:
            fields["engine"] = fields["engine"].replace("_", "-")
            releases.append(ReleaseTag(tag, release, motor=fields))
        else:
            releases.append(ReleaseTag(tag, release, ARCHITECTURES.get(fields["arch"])))
    return sorted(
        releases,
        key=lambda tag: (
            tag.name != f"v{tag.release}",
            tag.architecture is not None,
            tag.name,
        ),
    )


def image_digest(value: object, reference: str) -> str:
    if not isinstance(value, str) or DIGEST.fullmatch(value) is None:
        msg = f"{reference} did not return a valid image digest"
        raise ValueError(msg)
    return value


def _normalize_platform(platform: str) -> str:
    return DEFAULT_PLATFORM_VARIANTS.get(platform, platform)


def _platform(data: object) -> str:
    if not isinstance(data, dict):
        return ""
    os_name = data.get("os")
    architecture = data.get("architecture")
    if not isinstance(os_name, str) or not isinstance(architecture, str):
        return ""
    variant = data.get("variant")
    if variant not in (None, "") and not isinstance(variant, str):
        return ""
    raw = f"{os_name}/{architecture}" + (f"/{variant}" if variant else "")
    return _normalize_platform(raw)


def platforms(crane: Crane, reference: str, digest: str) -> tuple[bool, dict[str, str]]:
    manifest = json.loads(crane("manifest", reference))
    if not isinstance(manifest, dict) or manifest.get("schemaVersion") != 2:
        msg = f"{reference} did not return a schema 2 manifest"
        raise ValueError(msg)
    media_type = manifest.get("mediaType")
    if media_type is not None and not isinstance(media_type, str):
        msg = f"{reference} returned an invalid manifest media type"
        raise ValueError(msg)
    descriptors = manifest.get("manifests")
    is_image = media_type in IMAGE_TYPES or (
        media_type is None
        and isinstance(manifest.get("config"), dict)
        and isinstance(manifest.get("layers"), list)
    )
    if is_image:
        if manifest.get("artifactType"):
            return False, {}
        platform = _platform(json.loads(crane("config", reference)))
        return False, {platform: digest} if platform in PLATFORMS else {}
    if not isinstance(descriptors, list) or (
        media_type is not None and media_type not in INDEX_TYPES
    ):
        msg = f"{reference} returned an unsupported manifest media type"
        raise ValueError(msg)

    children: dict[str, str] = {}
    for descriptor in descriptors:
        if not isinstance(descriptor, dict):
            msg = f"{reference} returned a malformed manifest descriptor"
            raise TypeError(msg)
        annotations = descriptor.get("annotations")
        if descriptor.get("artifactType") or (
            isinstance(annotations, dict)
            and annotations.get("vnd.docker.reference.type") == "attestation-manifest"
        ):
            continue
        platform = _platform(descriptor.get("platform"))
        child_type = descriptor.get("mediaType")
        if (
            platform not in PLATFORMS
            or not isinstance(child_type, str)
            or child_type not in IMAGE_TYPES
        ):
            continue
        digest = image_digest(descriptor.get("digest"), reference)
        if children.setdefault(platform, digest) != digest:
            msg = f"{reference} has conflicting manifests for {platform}"
            raise ValueError(msg)
    return True, children


def image_candidates(
    crane: Crane,
    repository: str,
    tag: ReleaseTag,
) -> Iterator[Candidate]:
    image = f"{repository}:{tag.name}"
    digest = image_digest(crane("digest", image).strip(), image)
    # Resolve a mutable tag once. All subsequent reads use the immutable digest.
    is_index, children = platforms(crane, f"{repository}@{digest}", digest)
    if tag.architecture is not None:
        expected = f"linux/{tag.architecture}"
        if expected not in children:
            msg = f"{image} architecture suffix does not match any image platform"
            raise ValueError(msg)
        children = {expected: children[expected]}
    for platform, manifest_digest in sorted(children.items()):
        candidate: Candidate = {
            "image": image,
            "release": tag.release,
            "platform": platform,
            "manifest_digest": manifest_digest,
        }
        if is_index:
            candidate["index_digest"] = digest
        if tag.motor is not None:
            candidate["motor"] = tag.motor
        yield candidate


def _tag_candidates(
    crane: Crane,
    repository: str,
    tag: ReleaseTag,
) -> Iterator[Candidate]:
    try:
        yield from image_candidates(crane, repository, tag)
    except (TypeError, ValueError) as error:
        sys.stderr.write(f"Could not inspect {repository}:{tag.name}: {error}\n")


def discover(
    crane: Crane,
    *,
    source: str | None = None,
    platform: str | None = None,
    version: str | None = None,
) -> dict:
    candidates = {}
    repositories = (SOURCES[source],) if source else SOURCES.values()
    for repository in repositories:
        for tag in release_tags(crane, repository):
            if version is not None and tag.release != version:
                continue
            if (
                platform
                and tag.architecture
                and platform != f"linux/{tag.architecture}"
            ):
                continue
            for candidate in _tag_candidates(crane, repository, tag):
                if platform and candidate["platform"] != platform:
                    continue
                # Keep Motor tags because they carry distinct packaging variants.
                variant = tag.name if tag.motor is not None else tag.release
                key = (
                    repository,
                    variant,
                    candidate["platform"],
                    candidate["manifest_digest"],
                )
                candidates.setdefault(key, candidate)
    return {
        "schema_version": 1,
        "candidates": sorted(
            candidates.values(),
            key=lambda entry: (entry["image"], entry["platform"]),
        ),
    }


def run_crane(executable: str, *args: str) -> str:
    result = subprocess.run(  # noqa: S603 - executable resolved from PATH; arguments are data.
        [executable, *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(map(int, version.split(".")))


def verify_router(docker: str, source: str, candidate: Candidate) -> dict:
    """Check the native CLI with an isolated container at the platform digest."""
    repository = SOURCES[source]
    platform = candidate["platform"]
    release = candidate["release"]
    digest = image_digest(candidate.get("manifest_digest"), str(candidate.get("image")))
    reference = f"{repository}@{digest}"
    executable = f"/usr/local/bin/{source}"
    subprocess.run(  # noqa: S603 - Fixed options with registry-derived image identity.
        [docker, "pull", "--platform", platform, reference],
        capture_output=True,
        check=True,
        text=True,
        timeout=120,
    )
    image_platform = _normalize_platform(
        subprocess.run(  # noqa: S603 - Examine the selected digest.
            [
                docker,
                "image",
                "inspect",
                "--format",
                "{{.Os}}/{{.Architecture}}{{if .Variant}}/{{.Variant}}{{end}}",
                reference,
            ],
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        ).stdout.strip(),
    )
    if image_platform != platform:
        msg = f"{reference} has platform {image_platform}, expected {platform}"
        raise IncompatibleImageError(msg)

    def run(*args: str) -> str:
        name = "runner-router-probe-" + uuid.uuid4().hex
        command = [
            docker,
            "run",
            "--rm",
            "--name",
            name,
            "--pull=never",
            "--platform",
            platform,
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65532:65532",
            "--memory=512m",
            "--cpus=1",
            "--pids-limit=128",
            "--entrypoint",
            executable,
            reference,
            *args,
        ]
        try:
            result = subprocess.run(  # noqa: S603 - Fixed digest and executable.
                command,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
        except subprocess.TimeoutExpired as error:
            subprocess.run(  # noqa: S603 - Remove the current timed-out probe.
                [docker, "rm", "-f", name],
                capture_output=True,
                check=False,
                timeout=15,
            )
            msg = f"{reference} timed out running {executable}"
            raise IncompatibleImageError(msg) from error
        except subprocess.CalledProcessError as error:
            if error.returncode == 125:
                raise
            detail = (error.stderr or error.stdout or "").strip()
            msg = f"{reference} failed running {executable} (exit {error.returncode})"
            if detail:
                msg = f"{msg}: {detail}"
            raise IncompatibleImageError(msg) from error
        return result.stdout + "\n" + result.stderr

    reported_version = run("--version")
    if f"{source} {release}" not in reported_version.splitlines():
        msg = f"{reference} did not report {source} {release}"
        raise IncompatibleImageError(msg)
    # The vLLM binary handles --prefill before its main argument parser.
    help_prefix = (
        ("--prefill", "http://127.0.0.1:19001") if source == "vllm-router" else ()
    )
    help_output = run(*help_prefix, "--help")
    advertised = set(
        re.findall(
            r"^\s*(?:-\w,?\s+)?(--[\w-]+)(?=\s|,|=|$)",
            help_output,
            re.MULTILINE,
        ),
    )
    if missing := ROUTER_FLAGS[source] - advertised:
        msg = (
            f"{reference} does not support required flags: {', '.join(sorted(missing))}"
        )
        raise IncompatibleImageError(msg)

    row = {
        "backend": "cpu",
        "backend_version": "",
        "original_backend_version": "",
        "backend_variant": "",
        "service": source,
        "service_version": release,
        "platform": platform,
        "docker_image": candidate["image"],
        "deprecated": False,
        "image_manifest_digest": digest,
    }
    if index_digest := candidate.get("index_digest"):
        row["image_index_digest"] = image_digest(index_digest, str(candidate["image"]))
    sys.stderr.write(f"Verified {candidate['image']} ({platform}, {digest}).\n")
    return row


def _coordinate(row: dict) -> tuple:
    return row.get("service"), row.get("service_version"), row.get("platform")


def publishable_router_tag(source: str, image: object, release: str) -> bool:
    return image == f"{SOURCES[source]}:v{release}"


def find_verified_routers(
    crane: Crane,
    published: list[dict],
    *,
    source: str,
    platform: str,
    verify: Callable[[Candidate], dict],
    exact_version: str | None = None,
) -> dict:
    existing = {
        version
        for row in published
        if row.get("backend") == "cpu"
        and row.get("service") == source
        and row.get("platform") == platform
        and isinstance(version := row.get("service_version"), str)
        and re.fullmatch(STABLE_VERSION, version)
    }
    output = {"schema_version": 1, "candidates": [], "verified": []}
    if exact_version in existing:
        return output
    floor = max(map(_version_key, existing), default=())
    repository = SOURCES[source]
    releases = (
        tag
        for tag in release_tags(crane, repository)
        if tag.name == f"v{tag.release}"
        and re.fullmatch(STABLE_VERSION, tag.release)
        and (
            tag.release == exact_version
            if exact_version is not None
            else _version_key(tag.release) > floor
        )
    )
    for tag in sorted(
        releases,
        key=lambda tag: _version_key(tag.release),
        reverse=True,
    ):
        for candidate in _tag_candidates(crane, repository, tag):
            if candidate["platform"] != platform:
                continue
            output["candidates"].append(candidate)
            try:
                output["verified"].append(verify(candidate))
            except ValueError as error:
                sys.stderr.write(
                    f"Could not verify {candidate['image']} ({platform}): {error}\n",
                )
            else:
                return output
    if exact_version:
        msg = f"No verified {source} {exact_version} image for {platform}"
        raise ValueError(msg)
    return output


def merge_catalog(path: Path, source: str, rows: list[dict]) -> int:
    """Append one verified CPU record per version and platform without replacing rows."""
    catalog = json.loads(path.read_text(encoding="utf-8"))
    occupied = {_coordinate(row) for row in catalog if row.get("backend") == "cpu"}
    additions = []
    for row in rows:
        coordinate = _coordinate(row)
        if (
            row.get("backend") != "cpu"
            or coordinate[0] != source
            or coordinate[2] not in PLATFORMS
            or not isinstance(coordinate[1], str)
            or re.fullmatch(STABLE_VERSION, coordinate[1]) is None
            or not publishable_router_tag(
                source,
                row.get("docker_image"),
                coordinate[1],
            )
            or "role_image" in row
        ):
            msg = f"Invalid {source} catalogue receipt: {coordinate}"
            raise ValueError(msg)
        image_digest(row.get("image_manifest_digest"), row["docker_image"])
        if "image_index_digest" in row:
            image_digest(row["image_index_digest"], row["docker_image"])
        if coordinate not in occupied:
            additions.append(row)
            occupied.add(coordinate)
    if additions:
        insert_at = max(
            (
                index + 1
                for index, entry in enumerate(catalog)
                if entry.get("backend") == "cpu" and entry.get("service") == source
            ),
            default=len(catalog),
        )
        catalog[insert_at:insert_at] = sorted(
            additions,
            key=lambda row: (
                tuple(-part for part in _version_key(row["service_version"])),
                row["platform"],
            ),
        )
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as temporary:
            json.dump(catalog, temporary, indent=2)
            temporary.write("\n")
        temporary_path = Path(temporary.name)
        try:
            temporary_path.chmod(path.stat().st_mode & 0o777)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return len(additions)


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if (
        args.verify or args.publish_catalog or args.merge_catalog
    ) and args.source not in ROUTER_FLAGS:
        parser.error(
            "a standalone Router source is required to verify or publish images",
        )
    if (args.verify or args.publish_catalog) and args.platform is None:
        parser.error("--platform is required to verify or publish Router images")
    if args.version:
        if args.verify or args.publish_catalog:
            if re.fullmatch(STABLE_VERSION, args.version) is None:
                parser.error("--version must be a stable release")
        elif re.fullmatch(VERSION, args.version) is None:
            parser.error("--version must be a valid release version")
    if args.require_native and (
        host_platform.system() != "Linux"
        or args.platform != f"linux/{ARCHITECTURES.get(host_platform.machine())}"
    ):
        parser.error("--require-native needs a Linux host matching --platform")


def _run(args: argparse.Namespace) -> dict:
    catalog = args.workspace / "gpustack_runner" / "runner.py.json"
    if args.merge_catalog is not None:
        rows = [
            row
            for path in args.merge_catalog
            for row in json.loads(path.read_text(encoding="utf-8"))["verified"]
        ]
        return {"published": merge_catalog(catalog, args.source, rows)}
    crane = shutil.which("crane")
    if crane is None:
        msg = "crane is required to discover role images"
        raise ValueError(msg)
    registry = partial(run_crane, crane)
    if args.verify or args.publish_catalog:
        docker = shutil.which("docker")
        if docker is None:
            msg = "docker is required to verify Router images"
            raise ValueError(msg)
        output = find_verified_routers(
            registry,
            json.loads(catalog.read_text(encoding="utf-8")),
            source=args.source,
            platform=args.platform,
            verify=partial(verify_router, docker, args.source),
            exact_version=args.version,
        )
        if args.publish_catalog:
            output["published"] = merge_catalog(
                catalog,
                args.source,
                output["verified"],
            )
        return output
    return discover(
        registry,
        source=args.source,
        platform=args.platform,
        version=args.version,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--platform", choices=sorted(PLATFORMS))
    parser.add_argument("--version", help="Filter or verify this specific release.")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--require-native", action="store_true")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument(
        "--verify",
        action="store_true",
        help="Emit a verification receipt without editing the catalog.",
    )
    operation.add_argument(
        "--publish-catalog",
        action="store_true",
        help="Verify and update the standalone Router catalog.",
    )
    operation.add_argument(
        "--merge-catalog",
        nargs="+",
        type=Path,
        help="Merge verified platform receipts into the standalone Router catalog.",
    )
    args = parser.parse_args()
    _validate_args(parser, args)
    try:
        output = _run(args)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        detail = (
            exc.stderr.strip()
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr
            else ""
        )
        suffix = f": {detail}" if detail else ""
        sys.stderr.write(f"Role image discovery failed: {exc}{suffix}\n")
        return 1
    json.dump(output, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
