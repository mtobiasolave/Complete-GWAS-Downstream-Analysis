"""Per-job status of a pipeline run, for the Munge, Genetic Correlation and Heritability tabs of app.py.

Each job's state comes from evidence that does not depend on clocks:
1. The run's own Snakemake log (logs/runs/{run_id}.log): job start / Slurm submission,
   `Finished jobid` and `Error in rule` events, matched to the job by its output path.
2. The run's overall state (app.run_status: exit code file, squeue, local process).
3. The content of the job's LDSC log (summary line present, no Python traceback).

File modification times are NOT compared with the run start time: on a cluster the outputs are
stamped by compute nodes / the file server, whose clocks need not match the Streamlit host's,
so freshly written outputs could look older than the run and be reported as failed.

Log lines parsed (Snakemake 9.24 and snakemake-executor-plugin-slurm 2.8 source; Snakemake <= 7's
"Finished job N." is accepted too):
    localrule ldsc_h2:                       job started (local engine; "rule ldsc_h2:" under Slurm)
        output: results/ldsc_h2/T.log
        jobid: 2
    Job 2 has been submitted with SLURM jobid 12345 (log: ...).
    Finished jobid: 2 (Rule: ldsc_h2)
    Error in rule ldsc_h2:
        jobid: 2
        output: results/ldsc_h2/T.log
"""

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Set

DONE = "✅ Done"
UP_TO_DATE = "✅ Done (already up to date)"
EARLIER = "✅ Done (earlier output, not re-run)"
RUNNING = "⏳ Running"
QUEUED = "🕒 Queued"
FAILED = "❌ Failed"
INVALID = "❌ Failed (no valid LDSC result)"
NOT_RUN = "❌ Not run (run failed)"
CANCELLED = "⛔ Cancelled"
UNKNOWN = "❔ Unknown"

ACTIVE_RUN = ("running", "pending")
SLURM_WAITING = {"PENDING", "CONFIGURING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "SUSPENDED"}

_JOB_RE = re.compile(r"^(?:local)?rule (\S+):\s*$")
# "Error in rule X:" (job error block) or the one-line "Error in rule X, jobid: N" logger message
_ERROR_RE = re.compile(r"^Error in rule ([^\s,:]+)(?:, jobid: (\d+))?:?\s*$")
_FIELD_RE = re.compile(r"^ {4}(jobid|output): (.*?)\s*$")
_FINISHED_RE = re.compile(r"^Finished job(?:id:)? (\d+)\b")
_SLURM_RE = re.compile(r"^Job (\d+) has been submitted with SLURM jobid (\d+)")
_DAG_RE = re.compile(r"^(?:Job stats:|Nothing to be done)")

# Success line each LDSC analysis writes only after it has a result (munge_sumstats.py,
# ldscore/sumstats.py, ldscore/regressions.py). "Conversion finished" / "Analysis finished" are
# not used: LDSC writes them in a `finally:` block, i.e. after failures too.
LDSC_SUCCESS_RE = {
    "munge": re.compile(r"^Writing summary statistics for [\d,]+ SNPs", re.M),
    "rg": re.compile(r"^(?:Summary of Genetic Correlation Results|Genetic Correlation: )", re.M),
    "h2": re.compile(r"^Total (?:Observed|Liability) scale h2: ", re.M),
}
# Real failures only: never a bare "error" substring, which matches "Standard Error" etc.
LDSC_FAILURE_RE = re.compile(
    r"^Traceback \(most recent call last\):|^ERROR (?:converting summary statistics|computing rg)", re.M
)


def ldsc_log_ok(text: str, kind: str) -> bool:
    """True if an LDSC log of `kind` (munge, rg, h2) holds a result and no traceback."""
    return bool(LDSC_SUCCESS_RE[kind].search(text)) and not LDSC_FAILURE_RE.search(text)


def output_ok(output: Path, kind: str, ldsc_log: Optional[Path] = None) -> bool:
    """Non-empty output whose LDSC log (`ldsc_log`, default the output itself) shows a result."""
    try:
        if output.stat().st_size == 0:
            return False
        text = Path(ldsc_log or output).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return ldsc_log_ok(text, kind)


@dataclass
class RunJobs:
    """Jobs seen in one run's Snakemake log."""

    jobids: Dict[str, int] = field(default_factory=dict)  # output path -> jobid
    finished: Set[int] = field(default_factory=set)
    failed: Set[int] = field(default_factory=set)
    slurm_ids: Dict[int, str] = field(default_factory=dict)  # jobid -> Slurm job id
    dag_built: bool = False

    def state(self, output: str) -> Optional[str]:
        """'failed', 'finished', 'started' or None (job not in this run's log)."""
        jobid = self.jobids.get(normalize(output))
        if jobid is None:
            return None
        if jobid in self.failed:
            return "failed"
        return "finished" if jobid in self.finished else "started"

    def slurm_id(self, output: str) -> Optional[str]:
        return self.slurm_ids.get(self.jobids.get(normalize(output)))


def normalize(path: str) -> str:
    return path.strip().replace("\\", "/")


def parse_run_log(text: str) -> RunJobs:
    """Job events of a Snakemake run log (controller output), keyed by output path."""
    jobs = RunJobs()
    block = None  # (is_error, {"jobid": int, "output": [paths]}) of the job/error block being read

    def close(block) -> None:
        if block is None or "jobid" not in block[1]:
            return
        is_error, fields = block
        for output in fields.get("output", []):
            jobs.jobids[output] = fields["jobid"]
        if is_error:
            jobs.failed.add(fields["jobid"])

    for line in text.splitlines():
        if block is not None:
            match = _FIELD_RE.match(line)
            if match:
                key, value = match.groups()
                if key == "jobid" and value.isdigit():
                    block[1]["jobid"] = int(value)
                elif key == "output":
                    block[1]["output"] = [normalize(p) for p in value.split(", ") if p.strip()]
                continue
            if line[:1].isspace() and line.strip():
                continue  # other fields of the block (input, log, shell, reason, ...)
            close(block)
            block = None

        if _JOB_RE.match(line):
            block = (False, {})
        elif _ERROR_RE.match(line):
            header_jobid = _ERROR_RE.match(line).group(2)
            block = (True, {"jobid": int(header_jobid)} if header_jobid else {})
        elif _FINISHED_RE.match(line):
            jobs.finished.add(int(_FINISHED_RE.match(line).group(1)))
        elif _SLURM_RE.match(line):
            jobid, slurm_id = _SLURM_RE.match(line).groups()
            jobs.slurm_ids[int(jobid)] = slurm_id
        elif _DAG_RE.match(line):
            jobs.dag_built = True
    close(block)
    return jobs


def resolve(
    state: Optional[str],
    run_status: str,
    output_valid: bool,
    forcerun: bool,
    dag_built: bool,
    slurm_state: Optional[str] = None,
) -> str:
    """Status label of one job.

    state: RunJobs.state() of the job's output; run_status: app.run_status() of the run;
    output_valid: output_ok() of the job; forcerun: the run re-ran this rule's jobs;
    slurm_state: squeue state of the job's Slurm job while the run is active.
    """
    if state == "failed":
        return FAILED
    if state == "finished":
        return DONE if output_valid else INVALID
    if state == "started":
        if run_status in ACTIVE_RUN:
            return QUEUED if slurm_state in SLURM_WAITING else RUNNING
        if run_status == "succeeded":  # exit 0 although the finish line is missing (truncated log)
            return DONE if output_valid else INVALID
        if run_status == "cancelled":
            return CANCELLED
        return UNKNOWN if run_status == "unknown" else FAILED  # run ended while the job ran

    # Job not (yet) in this run's log
    if run_status in ACTIVE_RUN:
        return UP_TO_DATE if output_valid and not forcerun else QUEUED
    if run_status == "succeeded":  # Snakemake exits 0 only if every target output exists
        return UP_TO_DATE if output_valid else FAILED
    if run_status == "cancelled":
        return CANCELLED
    if output_valid and not forcerun and dag_built:
        return EARLIER
    return UNKNOWN if run_status == "unknown" else NOT_RUN


def run_statuses(
    jobs: RunJobs,
    outputs: Dict[str, str],
    run_status: str,
    output_valid: Callable[[str], bool],
    forcerun: bool,
    slurm_states: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """{key: status label} for `outputs` ({key: output path relative to the repository root})."""
    slurm_states = slurm_states or {}
    return {
        key: resolve(
            jobs.state(output), run_status, output_valid(key), forcerun, jobs.dag_built,
            slurm_states.get(jobs.slurm_id(output) or ""),
        )
        for key, output in outputs.items()
    }


def unfinished_slurm_ids(jobs: RunJobs, outputs: Iterable[str]) -> list:
    """Slurm job ids of submitted jobs that have neither finished nor failed."""
    return sorted({
        jobs.slurm_id(output) for output in outputs
        if jobs.state(output) == "started" and jobs.slurm_id(output)
    })


def squeue_states(slurm_ids: Iterable[str], runner=subprocess.run) -> Dict[str, str]:
    """{Slurm job id: state} from one squeue call; jobs that left the queue are absent."""
    slurm_ids = list(slurm_ids)
    if not slurm_ids:
        return {}
    try:
        out = runner(
            ["squeue", "-h", "-j", ",".join(slurm_ids), "-o", "%i %T"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    states = {}
    for line in (out.stdout or "").splitlines():
        parts = line.split()
        if len(parts) == 2:
            states[parts[0]] = parts[1].upper()
    return states
