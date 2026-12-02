"""Tests for scripts/job_status.py: per-job status of the Munge, Genetic Correlation and h2 tabs.

Run from the repository root:
    python -m unittest discover -s tests
"""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import job_status as js  # noqa: E402

# Snakemake 9.24 output of a local h2 run (format of logs/runs/run_*.log; paths shortened)
H2_RUN_LOG = """\
Building DAG of jobs...
Provided cores: 2
Job stats:
job           count
----------  -------
ldsc_h2           2
h2_summary        1
h2                1
total             4

Select jobs to execute...
Execute 2 jobs...

[Wed Nov  4 15:29:18 2026]
localrule ldsc_h2:
    input: results/munged/A.sumstats.gz, ../ldsc/ldsc.py
    output: results/ldsc_h2/A.log
    log: results/ldsc_h2/stdout/A.log
    jobid: 2
    reason: Missing output files: results/ldsc_h2/A.log
    wildcards: h2_trait=A
    resources: tmpdir=/tmp
[Wed Nov  4 15:29:18 2026]
localrule ldsc_h2:
    input: results/munged/B.sumstats.gz, ../ldsc/ldsc.py
    output: results/ldsc_h2/B.log
    log: results/ldsc_h2/stdout/B.log
    jobid: 4
    reason: Missing output files: results/ldsc_h2/B.log
    wildcards: h2_trait=B
    resources: tmpdir=/tmp
[Wed Nov  4 15:29:38 2026]
Finished jobid: 4 (Rule: ldsc_h2)
1 of 4 steps (25%) done
[Wed Nov  4 15:29:39 2026]
Finished jobid: 2 (Rule: ldsc_h2)
2 of 4 steps (50%) done
"""

# Slurm executor (plugin 2.8 message), one job failed, one finished, one still submitted
SLURM_RUN_LOG = """\
Job stats:
job        count
-------  -------
ldsc_h2        3
[Tue Dec  1 10:00:00 2026]
rule ldsc_h2:
    input: results/munged/A.sumstats.gz, ../ldsc/ldsc.py
    output: results/ldsc_h2/A.log
    log: results/ldsc_h2/stdout/A.log
    jobid: 1
    wildcards: h2_trait=A
Job 1 has been submitted with SLURM jobid 501 (log: logs/slurm/rule_ldsc_h2/A/501.log).
[Tue Dec  1 10:00:00 2026]
rule ldsc_h2:
    output: results/ldsc_h2/B.log
    jobid: 2
Job 2 has been submitted with SLURM jobid 502 (log: logs/slurm/rule_ldsc_h2/B/502.log).
[Tue Dec  1 10:00:00 2026]
rule ldsc_h2:
    output: results/ldsc_h2/C.log
    jobid: 3
Job 3 has been submitted with SLURM jobid 503 (log: logs/slurm/rule_ldsc_h2/C/503.log).
[Tue Dec  1 10:01:00 2026]
Finished jobid: 1 (Rule: ldsc_h2)
1 of 4 steps (25%) done
[Tue Dec  1 10:01:30 2026]
Error in rule ldsc_h2:
    message: SLURM-job '502' failed, SLURM status is: 'FAILED'. For further error details see the cluster/cloud log and the log files of the involved rule(s).
    jobid: 2
    input: results/munged/B.sumstats.gz, ../ldsc/ldsc.py
    output: results/ldsc_h2/B.log
    log: results/ldsc_h2/stdout/B.log, logs/slurm/rule_ldsc_h2/B/502.log (check log file(s) for error details)
    shell:
        python -u ../ldsc/ldsc.py --h2 results/munged/B.sumstats.gz --out results/ldsc_h2/B > results/ldsc_h2/stdout/B.log 2>&1
        (command exited with non-zero exit code)
    external_jobid: 502
"""

H2_OBSERVED_LOG = """\
Beginning analysis at Thu Nov  5 12:26:16 2026
Using two-step estimator with cutoff at 30.
Total Observed scale h2: 0.0213 (0.0009)
Lambda GC: 1.3824
Intercept: 0.9943 (0.0105)
Analysis finished at Thu Nov  5 12:26:36 2026
Total time elapsed: 20.89s
"""
H2_LIABILITY_LOG = H2_OBSERVED_LOG.replace("Total Observed scale h2: 0.0213 (0.0009)",
                                           "Total Liability scale h2: 0.0224 (0.001)")
# LDSC writes "Analysis finished" in a finally: block, i.e. also after a crash
H2_CRASHED_LOG = """\
Beginning analysis at Thu Nov  5 12:26:16 2026
Traceback (most recent call last):
  File "ldsc.py", line 640, in <module>
ValueError: Could not find SNP column.
Analysis finished at Thu Nov  5 12:26:17 2026
"""
RG_LOG = """\
Genetic Correlation
-------------------
Genetic Correlation: 0.4521 (0.0612)
Z-score: 7.3866
P: 1.5101e-13

Summary of Genetic Correlation Results
p1 p2 rg se z p h2_obs h2_obs_se
Standard Error columns (se, h2_obs_se) must not count as errors
Analysis finished at Thu Nov  5 12:40:00 2026
"""
RG_NAN_LOG = "Genetic Correlation: nan (nan) (h2  out of bounds)\n\nSummary of Genetic Correlation Results\n"
MUNGE_LOG = """\
Writing summary statistics for 1217311 SNPs (1203221 with nonmissing beta) to results/munged/A.sumstats.gz.

Metadata:
Mean chi^2 = 1.402

Conversion finished at Mon Oct 27 13:12:28 2026
"""
MUNGE_FAILED_LOG = """\

ERROR converting summary statistics:

Traceback (most recent call last):
ValueError: Could not find SNP column.

Conversion finished at Mon Oct 27 13:12:28 2026
"""


class LdscLogTests(unittest.TestCase):
    def test_success_markers(self):
        self.assertTrue(js.ldsc_log_ok(H2_OBSERVED_LOG, "h2"))
        self.assertTrue(js.ldsc_log_ok(H2_LIABILITY_LOG, "h2"))
        self.assertTrue(js.ldsc_log_ok(RG_LOG, "rg"))
        self.assertTrue(js.ldsc_log_ok(MUNGE_LOG, "munge"))

    def test_standard_error_text_is_not_a_failure(self):
        self.assertTrue(js.ldsc_log_ok(RG_LOG + "Standard Error: 0.06\nSE of rg\n", "rg"))

    def test_rg_not_estimable_is_still_a_result(self):
        self.assertTrue(js.ldsc_log_ok(RG_NAN_LOG, "rg"))

    def test_finished_banner_alone_is_not_success(self):
        self.assertFalse(js.ldsc_log_ok(H2_CRASHED_LOG, "h2"))
        self.assertFalse(js.ldsc_log_ok(MUNGE_FAILED_LOG, "munge"))
        self.assertFalse(js.ldsc_log_ok(H2_OBSERVED_LOG + "Traceback (most recent call last):\n", "h2"))
        self.assertFalse(js.ldsc_log_ok("", "rg"))


class ParseRunLogTests(unittest.TestCase):
    def test_snakemake9_local_run(self):
        jobs = js.parse_run_log(H2_RUN_LOG)
        self.assertTrue(jobs.dag_built)
        self.assertEqual(jobs.state("results/ldsc_h2/A.log"), "finished")
        self.assertEqual(jobs.state("results/ldsc_h2/B.log"), "finished")
        self.assertIsNone(jobs.state("results/ldsc_h2/C.log"))

    def test_slurm_run(self):
        jobs = js.parse_run_log(SLURM_RUN_LOG)
        self.assertEqual(jobs.state("results/ldsc_h2/A.log"), "finished")
        self.assertEqual(jobs.state("results/ldsc_h2/B.log"), "failed")
        self.assertEqual(jobs.state("results/ldsc_h2/C.log"), "started")
        self.assertEqual(js.unfinished_slurm_ids(jobs, ["results/ldsc_h2/A.log", "results/ldsc_h2/C.log"]), ["503"])

    def test_windows_line_endings_and_backslashes(self):
        jobs = js.parse_run_log(H2_RUN_LOG.replace("\n", "\r\n").replace("results/ldsc_h2/A.log", r"results\ldsc_h2\A.log"))
        self.assertEqual(jobs.state("results/ldsc_h2/A.log"), "finished")

    def test_older_and_one_line_formats(self):
        log = (
            "localrule ldsc_rg:\n    output: results/ldsc_rg/A__B.log\n    jobid: 7\n"
            "localrule ldsc_rg:\n    output: results/ldsc_rg/A__C.log\n    jobid: 8\n"
            "Finished job 7.\nError in rule ldsc_rg, jobid: 8\n"
        )
        jobs = js.parse_run_log(log)
        self.assertEqual(jobs.state("results/ldsc_rg/A__B.log"), "finished")
        self.assertEqual(jobs.state("results/ldsc_rg/A__C.log"), "failed")

    def test_failure_before_dag(self):
        jobs = js.parse_run_log("Building DAG of jobs...\nValueError: No sample-size column in header [...]\n")
        self.assertFalse(jobs.dag_built)
        self.assertIsNone(jobs.state("results/ldsc_h2/A.log"))


class ResolveTests(unittest.TestCase):
    def test_finished_jobs(self):
        self.assertEqual(js.resolve("finished", "succeeded", True, True, True), js.DONE)
        self.assertEqual(js.resolve("finished", "running", True, False, True), js.DONE)
        self.assertEqual(js.resolve("finished", "succeeded", False, False, True), js.INVALID)

    def test_failed_job(self):
        self.assertEqual(js.resolve("failed", "failed", False, False, True), js.FAILED)
        self.assertEqual(js.resolve("failed", "running", False, False, True), js.FAILED)

    def test_active_jobs(self):
        self.assertEqual(js.resolve("started", "running", False, False, True), js.RUNNING)
        self.assertEqual(js.resolve("started", "running", False, False, True, "PENDING"), js.QUEUED)
        self.assertEqual(js.resolve("started", "running", False, False, True, "RUNNING"), js.RUNNING)
        self.assertEqual(js.resolve(None, "running", False, False, True), js.QUEUED)
        self.assertEqual(js.resolve(None, "pending", False, False, False), js.QUEUED)
        self.assertEqual(js.resolve(None, "running", True, False, True), js.UP_TO_DATE)
        self.assertEqual(js.resolve(None, "running", True, True, True), js.QUEUED)

    def test_finished_runs(self):
        self.assertEqual(js.resolve(None, "succeeded", True, False, True), js.UP_TO_DATE)
        self.assertEqual(js.resolve(None, "succeeded", False, False, True), js.FAILED)
        self.assertEqual(js.resolve("started", "succeeded", True, False, True), js.DONE)
        self.assertEqual(js.resolve("started", "failed", False, False, True), js.FAILED)
        self.assertEqual(js.resolve(None, "failed", True, False, True), js.EARLIER)
        self.assertEqual(js.resolve(None, "failed", True, False, False), js.NOT_RUN)
        self.assertEqual(js.resolve(None, "failed", True, True, True), js.NOT_RUN)
        self.assertEqual(js.resolve(None, "failed", False, False, True), js.NOT_RUN)
        self.assertEqual(js.resolve("started", "cancelled", False, False, True), js.CANCELLED)
        self.assertEqual(js.resolve(None, "cancelled", False, False, True), js.CANCELLED)
        self.assertEqual(js.resolve("started", "unknown", False, False, True), js.UNKNOWN)


class RunStatusesOnDiskTests(unittest.TestCase):
    """End to end over temp files, as app.job_statuses does for each tab."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel: str, text: str, age_s: float = 0) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if age_s:
            stamp = time.time() - age_s
            os.utime(path, (stamp, stamp))
        return path

    def statuses(self, log, outputs, run_status, kind, forcerun, ldsc_logs=None, slurm_states=None):
        ldsc_logs = ldsc_logs or {}
        return js.run_statuses(
            js.parse_run_log(log), outputs, run_status,
            lambda key: js.output_ok(self.root / outputs[key], kind, ldsc_logs.get(key)),
            forcerun, slurm_states,
        )

    def test_completed_h2_run_with_skewed_clock_is_successful(self):
        """Regression: finished h2 jobs were all 'Failed' when output mtimes predate the run start."""
        day = 86400
        self.write("results/ldsc_h2/A.log", H2_OBSERVED_LOG, age_s=day)
        self.write("results/ldsc_h2/B.log", H2_LIABILITY_LOG, age_s=day)
        outputs = {"A": "results/ldsc_h2/A.log", "B": "results/ldsc_h2/B.log"}
        self.assertEqual(
            self.statuses(H2_RUN_LOG, outputs, "succeeded", "h2", forcerun=True),
            {"A": js.DONE, "B": js.DONE},
        )

    def test_slurm_h2_run_in_progress_and_after_failure(self):
        self.write("results/ldsc_h2/A.log", H2_OBSERVED_LOG)
        self.write("results/ldsc_h2/C.log", H2_OBSERVED_LOG)  # earlier result, being re-run
        outputs = {t: f"results/ldsc_h2/{t}.log" for t in "ABCD"}
        live = self.statuses(SLURM_RUN_LOG, outputs, "running", "h2", forcerun=True, slurm_states={"503": "PENDING"})
        self.assertEqual(live, {"A": js.DONE, "B": js.FAILED, "C": js.QUEUED, "D": js.QUEUED})
        live = self.statuses(SLURM_RUN_LOG, outputs, "running", "h2", forcerun=True, slurm_states={"503": "RUNNING"})
        self.assertEqual(live["C"], js.RUNNING)
        final = self.statuses(SLURM_RUN_LOG, outputs, "failed", "h2", forcerun=True)
        self.assertEqual(final, {"A": js.DONE, "B": js.FAILED, "C": js.FAILED, "D": js.NOT_RUN})

    def test_rg_pairs(self):
        self.write("results/ldsc_rg/A__B.log", RG_LOG)
        self.write("results/ldsc_rg/A__C.log", RG_NAN_LOG)
        log = (
            "Job stats:\nlocalrule ldsc_rg:\n    output: results/ldsc_rg/A__B.log\n    jobid: 1\n"
            "Finished jobid: 1 (Rule: ldsc_rg)\n"
        )
        outputs = {"A__B": "results/ldsc_rg/A__B.log", "A__C": "results/ldsc_rg/A__C.log"}
        self.assertEqual(
            self.statuses(log, outputs, "succeeded", "rg", forcerun=False),
            {"A__B": js.DONE, "A__C": js.UP_TO_DATE},
        )

    def test_munge_needs_valid_ldsc_log(self):
        self.write("results/munged/A.sumstats.gz", "gz-bytes")
        self.write("results/munged/A.log", MUNGE_LOG)
        self.write("results/munged/B.sumstats.gz", "gz-bytes")
        self.write("results/munged/B.log", MUNGE_FAILED_LOG)
        self.write("results/munged/C.sumstats.gz", "")
        self.write("results/munged/C.log", MUNGE_LOG)
        log = "".join(
            f"localrule munge_sumstats:\n    output: results/munged/{t}.sumstats.gz\n    jobid: {i}\n"
            f"Finished jobid: {i} (Rule: munge_sumstats)\n"
            for i, t in enumerate("ABC", start=1)
        )
        outputs = {t: f"results/munged/{t}.sumstats.gz" for t in "ABC"}
        ldsc_logs = {t: self.root / f"results/munged/{t}.log" for t in "ABC"}
        self.assertEqual(
            self.statuses(log, outputs, "succeeded", "munge", forcerun=True, ldsc_logs=ldsc_logs),
            {"A": js.DONE, "B": js.INVALID, "C": js.INVALID},
        )

    def test_failure_before_any_job(self):
        """A run that failed while building the DAG (e.g. 'No sample-size column') ran nothing."""
        self.write("results/ldsc_h2/A.log", H2_OBSERVED_LOG)
        outputs = {"A": "results/ldsc_h2/A.log", "B": "results/ldsc_h2/B.log"}
        self.assertEqual(
            self.statuses("Building DAG of jobs...\nValueError: x\n", outputs, "failed", "h2", forcerun=False),
            {"A": js.NOT_RUN, "B": js.NOT_RUN},
        )


class SqueueTests(unittest.TestCase):
    def test_parses_states(self):
        def runner(cmd, **kwargs):
            self.assertEqual(cmd[:4], ["squeue", "-h", "-j", "501,503"])
            return subprocess.CompletedProcess(cmd, 0, stdout="501 RUNNING\n503 PENDING\n", stderr="")
        self.assertEqual(js.squeue_states(["501", "503"], runner), {"501": "RUNNING", "503": "PENDING"})

    def test_no_ids_or_no_squeue(self):
        self.assertEqual(js.squeue_states([]), {})

        def missing(cmd, **kwargs):
            raise FileNotFoundError("squeue")
        self.assertEqual(js.squeue_states(["1"], missing), {})


if __name__ == "__main__":
    unittest.main()
