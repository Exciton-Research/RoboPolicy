"""Publish data-only workbench packages without installing the simulation application."""

from .releases import verify_release


def release_package(
    release, output, *, identity, package_version="0.1.0", kind="workflow", evaluation=False
):
    try:
        from robogogogo_sdk.builders import from_release
    except ImportError as error:
        raise ImportError("Package export requires robopolicy's 'packages' extra") from error

    verify_release(release)
    return from_release(
        release,
        output,
        identity=identity,
        package_version=package_version,
        kind=kind,
        evaluation=evaluation,
    )
