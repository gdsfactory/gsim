"""Exercise automatic release preparation with temporary Git repositories."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

script_path = Path(__file__).parents[1] / ".github/scripts/release_version.py"
script_spec = importlib.util.spec_from_file_location("release_version", script_path)
assert script_spec is not None
assert script_spec.loader is not None
release_version = importlib.util.module_from_spec(script_spec)
script_spec.loader.exec_module(release_version)

REPOSITORY = "example/gsim"
DISPATCH = (
    "gh",
    "workflow",
    "run",
    "release.yml",
    "--repo",
    REPOSITORY,
    "--ref",
    "0.11.0",
)


@pytest.fixture
def repository(tmp_path, monkeypatch):
    git_executable = shutil.which("git")
    if git_executable is None:
        pytest.skip("Release integration tests require Git")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    run = release_version.run

    def git(*arguments):
        return run(git_executable, *arguments)

    git("init", "--bare", str(tmp_path / "origin.git"))
    git("init", "--initial-branch=main")
    git("config", "user.name", "Release tests")
    git("config", "user.email", "release-test@example.com")
    git("remote", "add", "origin", str(tmp_path / "origin.git"))

    def commit(version, overrides=None):
        files = {
            "pyproject.toml": f'[project]\nversion = "{version}"\n',
            "tbump.toml": (
                f'[version]\ncurrent = "{version}"\n'
                '[git]\ntag_template = "{new_version}"\n'
            ),
            "src/gsim/__init__.py": f'__version__ = "{version}"\n',
            "README.md": f"# gsim {version}\n",
            **(overrides or {}),
        }
        for filename, contents in files.items():
            path = checkout / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")
        git("add", ".")
        git("commit", "--allow-empty", "-m", f"Test version {version}")
        return git("rev-parse", "HEAD")

    def remote_tags():
        return {
            ref.removeprefix("refs/tags/"): revision
            for revision, ref in (
                row.split() for row in git("ls-remote", "--tags", "origin").splitlines()
            )
        }

    released = commit("0.10.0")
    git("tag", "0.10.0", released)
    git("push", "origin", "refs/tags/0.10.0")
    state = SimpleNamespace(
        releases=[[{"tag_name": "0.10.0", "draft": False}]],
        runs=[],
        dispatches=[],
        failed_command=None,
    )

    def run_with_fake_github(*command):
        if command[0] == "git":
            return git(*command[1:])
        assert command[0] == "gh"
        if command[1] == state.failed_command:
            raise subprocess.CalledProcessError(1, command, stderr="GitHub unavailable")
        if command[1] == "api":
            return json.dumps(state.releases)
        if command[1] == "run":
            return json.dumps(state.runs)
        assert command[:4] == ("gh", "workflow", "run", "release.yml")
        state.dispatches.append(command)
        return ""

    monkeypatch.setattr(release_version, "run", run_with_fake_github)
    return SimpleNamespace(
        git=git, commit=commit, remote_tags=remote_tags, released=released, state=state
    )


def test_publishes_the_next_tested_commit_when_the_bump_run_fails(repository):
    repository.commit("0.11.0")
    tested_commit = repository.commit("0.11.0")
    repository.commit("0.11.0", {"unrelated.txt": "A later checkout\n"})
    # Release Drafter can already have a draft for this version.
    repository.state.releases.insert(0, [{"tag_name": "0.11.0", "draft": True}])

    release_version.release_version(tested_commit, REPOSITORY)

    assert repository.remote_tags()["0.11.0"] == tested_commit
    assert repository.state.dispatches == [DISPATCH]


def test_retry_reuses_remote_tag_after_failed_dispatch(repository):
    tested_commit = repository.commit("0.11.0")
    repository.state.failed_command = "workflow"
    with pytest.raises(subprocess.CalledProcessError):
        release_version.release_version(tested_commit, REPOSITORY)

    assert repository.remote_tags()["0.11.0"] == tested_commit

    # A subsequent successful push and fresh fetch can also recover the release.
    repository.git("tag", "--delete", "0.11.0")
    repository.git("fetch", "--tags", "origin")
    followup = repository.commit("0.11.0")
    repository.state.failed_command = None
    release_version.release_version(followup, REPOSITORY)

    assert repository.remote_tags()["0.11.0"] == tested_commit
    assert repository.state.dispatches == [DISPATCH]


def test_skips_existing_release_and_avoids_duplicate_dispatch(repository):
    release_version.release_version(repository.released, REPOSITORY)
    assert repository.remote_tags() == {"0.10.0": repository.released}
    assert repository.state.dispatches == []

    tested_commit = repository.commit("0.11.0")
    release_version.release_version(tested_commit, REPOSITORY)
    repository.state.runs = [{"status": "queued"}]
    release_version.release_version(tested_commit, REPOSITORY)

    repository.state.runs = [{"status": "completed"}]
    repository.state.releases.append([{"tag_name": "0.11.0", "draft": False}])
    release_version.release_version(tested_commit, REPOSITORY)

    assert repository.state.dispatches == [DISPATCH]


def test_retries_completed_run_when_github_release_is_unpublished(repository):
    tested_commit = repository.commit("0.11.0")
    release_version.release_version(tested_commit, REPOSITORY)

    repository.state.runs = [{"status": "completed"}]
    repository.state.releases.insert(0, [{"tag_name": "0.11.0", "draft": True}])
    release_version.release_version(tested_commit, REPOSITORY)

    assert repository.remote_tags()["0.11.0"] == tested_commit
    assert repository.state.dispatches == [DISPATCH, DISPATCH]


@pytest.mark.parametrize("version", ["0.9.9", "0.11.0rc1", "0.011.0"])
def test_rejects_downgrades_and_unsupported_versions(repository, version):
    too_old = repository.commit(version)

    with pytest.raises(ValueError, match=r"older than|stable major\.minor\.patch"):
        release_version.release_version(too_old, REPOSITORY)

    assert repository.remote_tags() == {"0.10.0": repository.released}
    assert repository.state.dispatches == []


@pytest.mark.parametrize(
    ("filename", "contents"),
    [
        ("README.md", "# gsim 0.10.0\n"),
        ("src/gsim/__init__.py", '__version__ = "0.10.0"\n'),
        (
            "tbump.toml",
            '[version]\ncurrent = "0.10.0"\n[git]\ntag_template = "{new_version}"\n',
        ),
    ],
)
def test_inconsistent_metadata_blocks_release(repository, filename, contents):
    tested_commit = repository.commit("0.11.0", {filename: contents})

    with pytest.raises(ValueError, match=r"Expected version 0\.11\.0"):
        release_version.release_version(tested_commit, REPOSITORY)

    assert repository.remote_tags() == {"0.10.0": repository.released}
    assert repository.state.dispatches == []


@pytest.mark.parametrize("wrong_tag_target", ["older_version", "untested_commit"])
def test_conflicting_tag_stays_in_place(repository, wrong_tag_target):
    tested_commit = repository.commit("0.11.0")
    different_commit = (
        repository.released
        if wrong_tag_target == "older_version"
        else repository.commit("0.11.0")
    )
    repository.git("tag", "0.11.0", different_commit)
    repository.git("push", "origin", "refs/tags/0.11.0")

    with pytest.raises(
        ValueError, match=r"different package version|outside .* history"
    ):
        release_version.release_version(tested_commit, REPOSITORY)

    assert repository.remote_tags()["0.11.0"] == different_commit
    assert repository.state.dispatches == []


def test_does_not_create_tag_if_release_lookup_fails(repository):
    tested_commit = repository.commit("0.11.0")
    repository.state.failed_command = "api"

    with pytest.raises(subprocess.CalledProcessError):
        release_version.release_version(tested_commit, REPOSITORY)

    assert repository.remote_tags() == {"0.10.0": repository.released}
    assert repository.state.dispatches == []
