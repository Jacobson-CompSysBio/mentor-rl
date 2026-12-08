#!/usr/bin/env python3
"""Node-hour ledger of this user's Slurm jobs for one week, kept in shared memory.

Writes three CSV spreadsheets to shared_memory/agents/:

  node_hours_summary.csv  totals for the week: all jobs, training, eval/test,
                          each model, model x category, LoRA vs full, and the
                          project allocation balance from showusage with how long it
                          lasts at the week's rate
  node_hours_daily.csv    one row per day: total, each category, each model
  node_hours_jobs.csv     one row per job that used nodes during the week

Node hours are allocated nodes x elapsed time inside the week, which is how
Frontier charges a job; a job that ran across a boundary counts only its hours
inside. Categories come from job names:

  training   train, qualification, and export jobs
  eval/test  validation, sealed test, merge, and generation-alarm jobs
             (alarms monitor training; they are also listed on their own)
  other      diagnostics and anything unrecognized

The default week is Monday 2026-11-30 through Sunday 2026-12-06:

    python scripts/node_hour_ledger.py --start 2026-11-30 --end 2026-12-06
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
import getpass
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "shared_memory" / "agents"
FIELDS = ("JobID", "JobName", "Account", "State", "Start", "End", "AllocNodes", "NNodes", "Timelimit")
COLUMNS = ("job_id", "job_name", "model", "category", "kind", "account", "state", "start", "end", "nodes",
           "time_limit_hours", "hours_in_window", "node_hours_in_window")
MODELS = ("inkling", "gpt-oss-120b", "other")
CATEGORIES = ("training", "eval/test", "other")
# Job names that say neither what they ran nor for which model.
NAMED_JOBS = {"s2_v4_216n": ("training", "train")}  # world_model_s2_v4.slurm: S2 v4 training
# Names without mode tags, verified against launch receipts and comparison notes.
NAMED_JOB_MODES = {
    "s2_v4_216n": "LoRA",  # Legacy launcher name reused by S2 v5 LoRA.
    "s2_v4_check": "LoRA",
    "s2_v4_prepare": "LoRA",
    "s1v11_gpt_qualification": "Full",
    "inkling1024_native_qual": "Full",
    "inkling1024_native_qual_replay": "Full",
    "inkling1024_native_qual_tp_adopt": "Full",
    "inkling1024_native_qual_tp_adopt_retry": "Full",
}
FINE_TUNING_MODES = ("LoRA", "Full", "Unassigned")
# Verified 87-update runs in launch_reports/s2_v6_from_s1_v10_20261204T013003Z.
GPT_OSS_S2_V6_TRAIN_JOBS = ("6074429", "6074431")  # LoRA, full


def model_of(name):
    lowered = name.lower()
    if "inkling" in lowered:
        return "inkling"
    if "oss120b" in lowered or "gpt" in lowered or lowered.startswith("s2"):
        return "gpt-oss-120b"  # only gpt-oss-120b has reached S2
    return "other"


def category_of(name):
    """(category, kind) from the job name; see the module docstring."""
    if name in NAMED_JOBS:
        return NAMED_JOBS[name]
    lowered = name.lower()
    if any(keyword in lowered for keyword in ("diag", "rccl", "probe", "smoke", "mem_")):
        return "other", "diagnostic"
    for keyword, category, kind in (
            ("alarm", "eval/test", "alarm"), ("validation", "eval/test", "validation"),
            ("_test", "eval/test", "test"), ("merge", "eval/test", "merge"), ("eval", "eval/test", "eval"),
            ("qual", "training", "qualification"), ("export", "training", "export"),
            ("train", "training", "train"), ("lora", "training", "train")):
        if keyword in lowered:
            return category, kind
    return "other", "diagnostic"


def slurm_time(value):
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None  # Unknown or None


def limit_hours(value):
    """Slurm time limit ([D-]HH:MM:SS) in hours."""
    if not re.fullmatch(r"[0-9:-]+", value):
        return 0.0
    days, _, clock = value.rpartition("-")
    parts = [int(part) for part in clock.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return int(days or 0) * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600


def jobs(start, end):
    result = subprocess.run(["sacct", "--user", getpass.getuser(), "--allocations", "--parsable2", "--noheader", "--noconvert",
                             "--starttime", start.isoformat(timespec="seconds"),
                             "--endtime", end.isoformat(timespec="seconds"), "--format", ",".join(FIELDS)],
                            check=True, capture_output=True, text=True)
    for line in result.stdout.splitlines():
        row = dict(zip(FIELDS, line.split("|")))
        if row["JobID"].isdigit():
            yield row


def hours_between(began, finished, low, high):
    """Hours of [began, finished] that fall inside [low, high]."""
    return max(0.0, (min(finished, high) - max(began, low)).total_seconds()) / 3600


def ledger(start, end, now):
    """One row per job that held nodes inside the window, with its run interval for daily totals."""
    rows = []
    for job in jobs(start, end):
        began = slurm_time(job["Start"])
        if began is None:
            continue  # never started
        finished = slurm_time(job["End"]) or now
        nodes = int(job["AllocNodes"] or 0) or int(job["NNodes"] or 0)
        used = hours_between(began, finished, start, min(end, now))
        if nodes == 0 or used == 0:
            continue
        category, kind = category_of(job["JobName"])
        rows.append({
            "job_id": job["JobID"], "job_name": job["JobName"], "model": model_of(job["JobName"]),
            "category": category, "kind": kind, "account": job["Account"], "state": job["State"].split()[0],
            "start": job["Start"], "end": job["End"], "nodes": nodes,
            "time_limit_hours": round(limit_hours(job["Timelimit"]), 2),
            "hours_in_window": round(used, 3), "node_hours_in_window": round(nodes * used, 1),
            "_interval": (began, finished)})
    return rows


def allocation():
    """Project allocation, usage, and remaining node hours as showusage reports them."""
    try:
        text = subprocess.run(["showusage"], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = []
    for project, total, used, remaining, mine in re.findall(r"^\s*(\w+)\s+(\d+)\s*\|\s*(\d+)\s+(-?\d+)\s*\|\s*(\d+)", text, re.M):
        found.append((project, int(total), int(used), int(remaining), int(mine)))
    return found


def total(rows, **match):
    return round(sum(row["node_hours_in_window"] for row in rows
                     if all(row[key] == value for key, value in match.items())), 1)


def fine_tuning_mode(name):
    name = name.lower()
    if name.startswith(("gpt_s1_replay_test_", "gpt_s1_replay_validation_")):
        return "Full"  # Nov 29 S1 full fine-tune replay, including S0 retention tests.
    tags = set(re.split(r"[-_]", name)) & {"lora", "full"}
    if len(tags) == 1:
        return "LoRA" if "lora" in tags else "Full"
    return NAMED_JOB_MODES.get(name, "Unassigned")


def fine_tuning_summary(rows, start, end):
    summary = [("LoRA vs full fine-tuning", "", "Weekly node-hours include failed jobs and retries"),
               ("Unassigned mode", "", "Shared jobs or jobs without a verified fine-tuning mode")]
    by_mode = {mode: [] for mode in FINE_TUNING_MODES}
    for row in rows:
        by_mode[fine_tuning_mode(row["job_name"])].append(row)

    for mode, mode_rows in by_mode.items():
        summary.append((f"  {mode} total", total(mode_rows), ""))
        for category in CATEGORIES:
            summary.append((f"  {mode} {category}", total(mode_rows, category=category), ""))
        for model in MODELS:
            summary.append((f"  {mode} model: {model}", total(mode_rows, model=model), ""))
    summary.append(("  LoRA minus full, total", round(total(by_mode["LoRA"]) - total(by_mode["Full"]), 1),
                    "Difference in weekly spend across different workloads"))

    comparison = {row["job_id"]: row for row in rows
                  if row["job_id"] in GPT_OSS_S2_V6_TRAIN_JOBS and row["state"] == "COMPLETED"
                  and start <= row["_interval"][0] <= row["_interval"][1] <= end}
    if len(comparison) == len(GPT_OSS_S2_V6_TRAIN_JOBS):
        lora, full = (comparison[job_id] for job_id in GPT_OSS_S2_V6_TRAIN_JOBS)
        lora_hours, full_hours = (row["node_hours_in_window"] for row in (lora, full))
        delta = round(lora_hours - full_hours, 1)
        summary.extend([
            ("GPT-OSS-120B S2 v6 training-job comparison", "",
             "Same 87 updates, 184 nodes and batch 184, with different S1 v10 checkpoints"),
            ("  S2 v6 LoRA r32 training", lora_hours, f"Slurm job {lora['job_id']}"),
            ("  S2 v6 full fine-tuning", full_hours, f"Slurm job {full['job_id']}"),
            ("  S2 v6 LoRA minus full", delta, f"{delta / full_hours:+.1%} versus full fine-tuning"),
        ])
    return summary


def daily(rows, start, end, now):
    """Node hours per day, split by category and model."""
    days = []
    day = start
    while day < min(end, now):
        following = day + timedelta(days=1)
        hours = [(row, row["nodes"] * hours_between(*row["_interval"], day, min(following, now))) for row in rows]
        entry = {"day": f"{day:%Y-%m-%d}", "weekday": f"{day:%a}",
                 "total": round(sum(value for _, value in hours), 1)}
        entry.update({category: round(sum(value for row, value in hours if row["category"] == category), 1)
                      for category in CATEGORIES})
        entry.update({f"model {model}": round(sum(value for row, value in hours if row["model"] == model), 1)
                      for model in MODELS})
        days.append(entry)
        day = following
    return days


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="2026-11-30", help="first day of the window (local time)")
    parser.add_argument("--end", default="2026-12-06", help="last day of the window, inclusive")
    args = parser.parse_args()
    start = datetime.fromisoformat(args.start)
    end = datetime.fromisoformat(args.end) + timedelta(days=1)
    now = datetime.now().replace(microsecond=0)
    rows = ledger(start, end, now)
    rows.sort(key=lambda row: (row["start"], row["job_id"]))
    days = daily(rows, start, end, now)
    used = total(rows)

    summary = [("window", f"{start:%a %Y-%m-%d} to {end - timedelta(days=1):%a %Y-%m-%d}",
                f"updated {now:%Y-%m-%d %H:%M} local"),
               ("total node hours used", used, f"{len(rows)} jobs"),
               ("training", total(rows, category="training"), "train, qualification, export"),
               ("eval/test", total(rows, category="eval/test"), "validation, sealed tests, merges, alarms"),
               ("  of which generation alarms", total(rows, kind="alarm"), "monitoring during training"),
               ("other", total(rows, category="other"), "diagnostics and unrecognized jobs")]
    for model in MODELS:
        summary.append((f"model: {model}", total(rows, model=model), ""))
        for category in CATEGORIES:
            value = total(rows, model=model, category=category)
            if value:
                summary.append((f"  {model} {category}", value, ""))
    rate = used / len(days) if days else 0.0
    summary.append(("average per day", round(rate, 1), f"{len(days)} days"))
    for project, granted, project_used, remaining, mine in allocation():
        summary += [(f"{project} allocation", granted, "showusage, current allocation period"),
                    (f"{project} used (project)", project_used, "through midnight yesterday"),
                    (f"{project} used (this user)", mine, ""),
                    (f"{project} remaining", remaining, "")]
        if rate > 0:
            summary.append((f"{project} days left at this week's rate", round(remaining / rate, 1),
                            f"{rate:.0f} node hours/day"))
    summary.extend(fine_tuning_summary(rows, start, end))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "node_hours_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "value", "note"))
        writer.writerows(summary)
    with (OUTPUT / "node_hours_daily.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(days[0]) if days else ["day"])
        writer.writeheader()
        writer.writerows(days)
    with (OUTPUT / "node_hours_jobs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for metric, value, note in summary:
        print(f"{metric:42} {value!s:>14}  {note}")


if __name__ == "__main__":
    main()
