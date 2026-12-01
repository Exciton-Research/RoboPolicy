"""Publish data-only workbench packages without installing the simulation application."""

import tempfile
from pathlib import Path

from .releases import verify_release


def format_reference():
    try:
        from robogogogo_sdk import data_formats
    except ImportError as error:
        raise ImportError("Format reference requires robopolicy's 'packages' extra") from error
    return data_formats()


def release_package(
    release,
    output,
    *,
    identity,
    package_version="0.1.0",
    kind="workflow",
    evaluation=False,
    archive=False,
):
    try:
        from robogogogo_sdk.builders import from_release
    except ImportError as error:
        raise ImportError("Package export requires robopolicy's 'packages' extra") from error

    verify_release(release)
    options = dict(
        identity=identity, package_version=package_version, kind=kind, evaluation=evaluation
    )
    if not archive:
        return from_release(release, output, **options)
    from robogogogo_sdk.archives import export_package

    output = Path(output).expanduser().absolute()
    if (
        output.exists()
        or output.is_symlink()
        or output.resolve().is_relative_to(Path(release).expanduser().resolve())
    ):
        raise ValueError("Choose a new package output outside the immutable release directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".package-", dir=output.parent) as temporary:
        source = Path(temporary) / "content"
        manifest = from_release(release, source, **options)
        export_package(source, output)
    return manifest
