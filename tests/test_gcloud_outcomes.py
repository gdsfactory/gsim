"""wait_for_outcomes: one outcome per job, one download per job, no network."""

from __future__ import annotations

import dataclasses
from collections import Counter

import pytest

from gsim import gcloud
from tests.test_gcloud_start import FakeJob


@pytest.fixture
def batch(monkeypatch):
    """Mock ``sim`` for three jobs: completed, failed, and a broken download.

    ``job-ok`` is still running on the first poll. Returns the download counter.
    """
    polls: Counter[str] = Counter()
    downloads: Counter[str] = Counter()

    def get_job(job_id):
        polls[job_id] += 1
        if job_id == "job-ok":
            status = "running" if polls[job_id] == 1 else "completed"
            return FakeJob(
                id=job_id,
                job_name="palace-ok",
                job_def_name="custom",
                status=status,
                exit_code=None if status == "running" else 0,
            )
        if job_id == "job-bad":
            return FakeJob(
                id=job_id,
                job_name="palace-bad",
                job_def_name="custom",
                status="failed",
                exit_code=1,
                status_reason="SolverError",
                download_urls={"output": "unused"},
            )
        return FakeJob(
            id=job_id, job_name="palace-dl", job_def_name="custom", status="completed"
        )

    def download_results(job, *, output_dir):
        downloads[job.id] += 1
        if job.id == "job-dl":
            raise OSError("connection reset")
        if job.id == "job-bad":
            log = output_dir / "palace.log"
            log.write_text("line 1\nmesh is singular\n")
            return {"output": log}
        data = output_dir / "result.csv"
        data.write_text("x")
        return {"output": data}

    monkeypatch.setattr(gcloud.sim, "get_job", get_job)
    monkeypatch.setattr(gcloud.sim, "download_results", download_results)
    monkeypatch.setattr(gcloud.time, "sleep", lambda _seconds: None)
    return downloads


IDS = ["job-dl", "job-ok", "job-bad"]


def test_one_outcome_per_job_in_input_order(tmp_path, batch):
    outcomes = gcloud.wait_for_outcomes(*IDS, verbose="quiet", parent_dir=tmp_path)

    assert list(outcomes) == IDS
    assert batch == {"job-dl": 1, "job-ok": 1, "job-bad": 1}

    ok = outcomes["job-ok"]
    assert ok.job_id == "job-ok"
    assert ok.status == "completed"
    assert ok.error is None
    assert ok.result_dir == tmp_path / "sim-data-palace-ok"
    assert "result.csv" in ok.result.files

    bad = outcomes["job-bad"]
    assert bad.status == "failed"
    assert bad.result is None
    assert bad.result_dir == tmp_path / "sim-data-palace-bad"
    assert bad.error is not None
    assert "exit code 1" in bad.error
    assert "Reason: SolverError" in bad.error
    assert "mesh is singular" in bad.error

    broken = outcomes["job-dl"]
    assert broken.status == "completed"
    assert broken.result is None
    assert broken.result_dir is None
    assert broken.error is not None
    assert "connection reset" in broken.error


def test_list_argument_and_repeated_ids(tmp_path, batch):
    outcomes = gcloud.wait_for_outcomes(
        ["job-ok", "job-ok"], verbose="quiet", parent_dir=tmp_path
    )

    assert list(outcomes) == ["job-ok"]
    assert batch == {"job-ok": 1}


def test_parse_failure_is_reported_for_that_job(tmp_path, batch, monkeypatch):
    def parse(job, run_result):
        if job.id == "job-ok":
            raise ValueError("bad file")
        return run_result

    monkeypatch.setattr(gcloud, "_parse_result", parse)

    outcomes = gcloud.wait_for_outcomes(
        "job-ok", "job-bad", verbose="quiet", parent_dir=tmp_path
    )

    assert outcomes["job-ok"].status == "completed"
    assert outcomes["job-ok"].result is None
    assert outcomes["job-ok"].result_dir == tmp_path / "sim-data-palace-ok"
    assert "bad file" in (outcomes["job-ok"].error or "")
    assert outcomes["job-bad"].status == "failed"
    assert batch == {"job-ok": 1, "job-bad": 1}


def test_wait_for_results_still_raises_on_failed_job(tmp_path, batch):
    with pytest.raises(RuntimeError, match="exit code 1"):
        gcloud.wait_for_results(
            "job-ok", "job-bad", verbose="quiet", parent_dir=tmp_path
        )

    # The finished job was downloaded once, not skipped and not repeated.
    assert batch == {"job-ok": 1, "job-bad": 1}


def test_wait_for_results_still_raises_download_error(tmp_path, batch):
    with pytest.raises(OSError, match="connection reset"):
        gcloud.wait_for_results("job-dl", verbose="quiet", parent_dir=tmp_path)
    assert batch == {"job-dl": 1}


def test_wait_for_results_returns_results_in_order(tmp_path, batch):
    results = gcloud.wait_for_results(
        "job-ok", "job-ok", verbose="quiet", parent_dir=tmp_path
    )

    assert len(results) == 2
    assert results[0] is results[1]
    assert batch == {"job-ok": 1}


def test_outcome_is_frozen():
    outcome = gcloud.JobOutcome("job-1", "completed")
    assert (outcome.result, outcome.result_dir, outcome.error) == (None, None, None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        outcome.status = "failed"  # type: ignore[misc]  # ty: ignore[invalid-assignment]


def test_empty_raises():
    with pytest.raises(ValueError, match="At least one job_id"):
        gcloud.wait_for_outcomes(verbose="quiet")


def test_exported_at_package_level():
    import gsim

    assert gsim.wait_for_outcomes is gcloud.wait_for_outcomes
    assert gsim.JobOutcome is gcloud.JobOutcome
