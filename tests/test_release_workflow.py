"""Verify retry behavior in the workflow that publishes built distributions."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def steps():
    workflow = Path(__file__).parents[1] / ".github/workflows/release.yml"
    return yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["release"][
        "steps"
    ]


def test_pypi_allows_recovery_after_a_partial_upload(steps):
    publish = next(step for step in steps if step.get("name") == "Release PYPI")
    assert publish["with"]["skip-existing"] == (
        "${{ github.event_name == 'workflow_dispatch' || github.run_attempt > 1 }}"
    )


@pytest.mark.parametrize(
    ("matching_releases", "expected_notes"),
    [
        ([], ""),
        (
            [{"tag_name": "0.11.0", "body": "This release", "draft": True}],
            "This release\n",
        ),
        (
            [
                {"tag_name": "0.11.0", "body": "Earlier draft", "draft": True},
                {"tag_name": "0.11.0", "body": "Published notes", "draft": False},
            ],
            "Published notes\n",
        ),
    ],
)
def test_retries_use_only_notes_for_the_current_tag(
    steps, tmp_path, matching_releases, expected_notes
):
    bash = shutil.which("bash")
    if os.name == "nt" or bash is None or shutil.which("jq") is None:
        pytest.skip("Release notes run on Ubuntu with Bash and jq")
    notes_step = next(step for step in steps if step.get("id") == "notes")
    release_pages = [
        [{"tag_name": "0.12.0", "body": "Future release", "draft": True}],
        matching_releases,
    ]
    output = tmp_path / "output"
    output.touch()
    # Accept only the read-only request so retries cannot consume draft notes.
    script = """
gh() {
  test "$*" = 'api --paginate --slurp repos/example/gsim/releases'
  printf '%s\\n' "$RELEASE_PAGES"
}
""" + notes_step["run"]
    subprocess.run(  # noqa: S603
        [bash, "-e", "-o", "pipefail", "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REPOSITORY": "example/gsim",
            "RELEASE_TAG": "0.11.0",
            "RELEASE_PAGES": json.dumps(release_pages),
        },
    )

    assert (tmp_path / "gsim-release-notes.md").read_text() == expected_notes
    assert output.read_text() == ("found=true\n" if expected_notes else "")
