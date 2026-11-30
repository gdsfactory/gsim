"""Tag a tested package version and dispatch the Release workflow."""

# ruff: noqa: INP001, T201

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tomllib

STABLE_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def run(*command: str) -> str:
    """Return command output and keep error output available to the caller."""
    return subprocess.run(  # noqa: S603
        command, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout.strip()


def read_file(commit: str, filename: str) -> str:
    """Read a file from the exact commit used for a release."""
    return run("git", "show", f"{commit}:{filename}")


def package_version(commit: str) -> str:
    """Read the version used when building the wheel and source distribution."""
    return tomllib.loads(read_file(commit, "pyproject.toml"))["project"]["version"]


def validate_metadata(commit: str, version: str) -> None:
    """Check every version value maintained by tbump before publishing."""
    config = tomllib.loads(read_file(commit, "tbump.toml"))
    module = ast.parse(read_file(commit, "src/gsim/__init__.py"))
    runtime_versions = [
        statement.value
        for statement in module.body
        if isinstance(statement, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in statement.targets
        )
    ]
    if config["git"]["tag_template"] != "{new_version}":
        raise ValueError("tbump.toml must use unprefixed version tags")
    if (
        config["version"]["current"] != version
        or read_file(commit, "README.md").splitlines()[:1] != [f"# gsim {version}"]
        or len(runtime_versions) != 1
        or not isinstance(runtime_versions[0], ast.Constant)
        or runtime_versions[0].value != version
    ):
        raise ValueError(
            f"Expected version {version} in pyproject.toml, tbump.toml, README.md, "
            "and src/gsim/__init__.py"
        )


def published_tags(repository: str) -> set[str]:
    """Return tags that already have a published GitHub release."""
    pages = json.loads(
        run("gh", "api", "--paginate", "--slurp", f"repos/{repository}/releases")
    )
    return {
        release["tag_name"]
        for page in pages
        for release in page
        if not release["draft"]
    }


def publish_in_progress(repository: str, version: str, commit: str) -> bool:
    """Check for a running or queued Release workflow for this tag."""
    runs = json.loads(
        run(
            "gh",
            "run",
            "list",
            "--repo",
            repository,
            "--workflow",
            "release.yml",
            "--branch",
            version,
            "--commit",
            commit,
            "--json",
            "status",
        )
    )
    return any(workflow_run["status"] != "completed" for workflow_run in runs)


def tagged_commit(version: str, tested_commit: str) -> str:
    """Verify that an existing tag belongs to this version's tested history."""
    commit = run("git", "rev-parse", f"refs/tags/{version}^{{commit}}")
    try:
        run("git", "merge-base", "--is-ancestor", commit, tested_commit)
    except subprocess.CalledProcessError as error:
        if error.returncode != 1:
            raise
        raise ValueError(
            f"Tag {version} is outside the tested commit's history"
        ) from error
    if package_version(commit) != version:
        raise ValueError(f"Tag {version} points to a different package version")
    validate_metadata(commit, version)
    return commit


def release_version(tested_commit: str, repository: str) -> None:
    """Dispatch the current version unless it is published or already in progress."""
    if not re.fullmatch(r"[0-9a-f]{40}", tested_commit):
        raise ValueError("Expected the full SHA of the tested commit")
    version = package_version(tested_commit)
    if not STABLE_VERSION.fullmatch(version):
        raise ValueError(
            f"Expected a stable major.minor.patch version, got {version!r}"
        )

    published = published_tags(repository)
    if version in published:
        print(f"Version {version} is already published.")
        return

    local_tags = set(run("git", "tag", "--list").splitlines())
    version_parts = tuple(map(int, version.split(".")))
    if any(
        tuple(map(int, tag.split("."))) > version_parts
        for tag in local_tags | published
        if STABLE_VERSION.fullmatch(tag)
    ):
        raise ValueError(f"Version {version} is older than an existing release or tag")
    validate_metadata(tested_commit, version)

    if version in local_tags:
        commit = tagged_commit(version, tested_commit)
        if publish_in_progress(repository, version, commit):
            print(f"Publishing {version} is already queued or running.")
            return
    else:
        commit = tested_commit
        run("git", "tag", version, commit)
        run("git", "push", "origin", f"refs/tags/{version}")

    # Tag pushes made with GITHUB_TOKEN do not trigger push workflows.
    run("gh", "workflow", "run", "release.yml", "--repo", repository, "--ref", version)
    print(f"Dispatched publication of {version} at {commit}.")


def main() -> int:
    """Read the tested SHA and repository supplied by GitHub Actions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit")
    parser.add_argument("repository")
    arguments = parser.parse_args()
    try:
        release_version(arguments.commit, arguments.repository)
    except subprocess.CalledProcessError as error:
        print(error.stderr.strip() or str(error), file=sys.stderr)
        return 1
    except (KeyError, ValueError, SyntaxError) as error:
        print(f"Automatic release failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
