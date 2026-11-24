"""S2 v3's eighteen shared-run metrics and immutable alarm requests.

Training and alarm writers log their own snapshot step on separate hidden custom axes.
They never set W&B's history step, so a late alarm is not discarded after newer
training updates. Detailed timing, padding, predictions, and alerts stay local.
"""
from __future__ import annotations

import importlib.metadata
import json
import math
import os
from pathlib import Path

from scripts.world_model_s0_comparison import file_sha256

TRACKING_SCHEMA = "mentor-rl-comparison-s2v3-eighteen-metrics-v3"
ALARM_SCHEMA = "mentor-rl-comparison-generation-alarm-request-v1"
WANDB_VERSION = "0.26.0"
STEP = "global_step"
GENERATION_STEP = "generation_global_step"
TRAIN_METRICS = tuple(
    name
    for prefix in ("train", "eval")
    for name in (f"{prefix}/loss", f"{prefix}/nll/reasoning",
                 f"{prefix}/nll/tool_call", f"{prefix}/nll/structured_final")
)
# Local reports retain all seven measured aggregates and their validation rules.
ALARM_METRICS = (
    "alarm/structured_accuracy", "alarm/worst_family_accuracy",
    "alarm/valid_trajectory_rate", "alarm/tool_correctness_rate", "alarm/mean_generated_tokens",
    "alarm/budget_failure_rate", "alarm/regression_warning",
)
GENERATION_METRICS = tuple(f"generation/{name}" for name in (
    "structured_accuracy", "structured_accuracy_se", "protected_structured_accuracy",
    "revised_structured_accuracy", "exact_tool_calls", "missing_call_rows",
    "wrong_result_rows", "format_error_rows", "length_limit_rows", "alert_count",
))
COHORT_METRICS = frozenset({"generation/protected_structured_accuracy", "generation/revised_structured_accuracy"})
PUBLISHED_ALARM_METRICS = GENERATION_METRICS
METRIC_NAMES = TRAIN_METRICS + PUBLISHED_ALARM_METRICS


def tracking_identity():
    mode = os.environ.get("WANDB_MODE", "online")
    if mode not in {"online", "shared", "disabled", "offline"}:
        raise ValueError(f"Unsupported comparison tracking mode: {mode}")
    return {"schema_version": TRACKING_SCHEMA, "metrics": list(METRIC_NAMES),
            "step_axis": STEP, "generation_step_axis": GENERATION_STEP, "wandb_version": WANDB_VERSION,
            "entity": os.environ.get("WANDB_ENTITY", "jail-ai"),
            "project": os.environ.get("WANDB_PROJECT", "mentor-sft"), "mode": mode}


def alarm_policy(root, every_updates):
    if root is None and every_updates is None:
        return None
    if root is None or type(every_updates) is not int or every_updates < 1:
        raise ValueError("Generation alarms require a root and positive cadence together")
    return {"schema_version": ALARM_SCHEMA, "root": str(Path(root).resolve()),
            "every_updates": every_updates, "initial_snapshot": False,
            "final_snapshot": True, "diagnostic_only": True}


def metric_values(metrics, step, *, alarm=False):
    if type(step) is not int or step < 0:
        raise ValueError("Invalid trainer metric step")
    names = GENERATION_METRICS if alarm else TRAIN_METRICS
    if alarm and set(metrics) != set(names):
        raise ValueError("Generation metrics must contain exactly the ten S2 v3 aggregates")
    values = {}
    for name in names:
        if name not in metrics:
            continue
        value = metrics[name]
        if alarm and name in COHORT_METRICS and value is None:
            continue
        # A window without targets in a segment has no mean, rather than zero loss.
        if not alarm and "/nll/" in name and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid numeric metric: {name}")
        if alarm:
            if name.endswith(("_rows", "_count")):
                if type(value) is not int:
                    raise ValueError(f"Generation count must be an integer: {name}")
            elif value > 1:
                raise ValueError(f"Generation rate is outside [0,1]: {name}")
        values[name] = value
    return {(GENERATION_STEP if alarm else STEP): step, **values} if values else {}


def _wandb():
    if importlib.metadata.version("wandb") != WANDB_VERSION:
        raise ValueError(f"Shared comparison tracking requires wandb {WANDB_VERSION}")
    import wandb
    return wandb


def _define_metrics(run):
    run.define_metric(STEP, hidden=True)
    run.define_metric(GENERATION_STEP, hidden=True)
    for name in TRAIN_METRICS:
        run.define_metric(name, step_metric=STEP, step_sync=False)
    for name in GENERATION_METRICS:
        run.define_metric(name, step_metric=GENERATION_STEP, step_sync=False)


def initialize_training_run(state, config, directory):
    tracking = state["tracking"]
    if tracking["mode"] == "disabled":
        return None
    alarms = state.get("alarm_policy") is not None
    if alarms and tracking["mode"] == "offline":
        raise ValueError("Shared generation-alarm tracking requires online W&B or explicit disabled diagnostics")
    wandb = _wandb()
    shared = tracking["mode"] in {"online", "shared"}
    run = wandb.init(entity=tracking["entity"], project=tracking["project"],
        id=state["run_id"], name=state["run_id"], resume="allow", dir=str(directory),
        mode="shared" if shared else "offline", config=config,
        settings=wandb.Settings(x_primary=True, x_label="training", x_disable_stats=True,
            console="off", x_update_finish_state=not alarms))
    if run is None or getattr(run, "disabled", False):
        raise RuntimeError("W&B did not create the requested training run")
    _define_metrics(run)
    return run


def log_training_metrics(run, metrics, step):
    values = metric_values(metrics, step)
    if run is not None and values:
        run.log(values)


def publish_alarm_metrics(metrics, *, step, run_id, entity="jail-ai", project="mentor-sft", directory=None):
    values = metric_values(metrics, step, alarm=True)
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Alarm tracking requires its training run ID")
    wandb = _wandb()
    kwargs = {"dir": str(directory)} if directory is not None else {}
    run = wandb.init(entity=entity, project=project, id=run_id, mode="shared", **kwargs,
        settings=wandb.Settings(x_primary=False, x_label="generation-alarm", x_disable_stats=True,
                               console="off", x_update_finish_state=False))
    try:
        _define_metrics(run)
        run.log(values)
    finally:
        run.finish()
    return values


def finalize_shared_run(*, run_id, entity="jail-ai", project="mentor-sft", directory=None):
    """Coordinator-only completion, after training and the final alarm finish."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Completion requires its training run ID")
    wandb = _wandb()
    kwargs = {"dir": str(directory)} if directory is not None else {}
    run = wandb.init(entity=entity, project=project, id=run_id, mode="shared", **kwargs,
        settings=wandb.Settings(x_primary=True, x_label="completion", x_disable_stats=True,
                               console="off", x_update_finish_state=True))
    run.finish()


def _immutable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("x") as output:
        json.dump(value, output, sort_keys=True, indent=2, allow_nan=False)
        output.write("\n")
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            if json.loads(path.read_text()) != value:
                raise ValueError(f"Immutable alarm identity changed: {path}")
    finally:
        temporary.unlink()
    return value


def write_alarm_run_identity(root, state, training_directory):
    if str(Path(root).resolve()) != state["alarm_policy"]["root"]:
        raise ValueError("Alarm root differs from the resumed run")
    names = ("run_id", "method_id", "stage", "model", "mode", "tiny_model", "matrix_sha256",
             "code_sha256", "tracking", "alarm_policy")
    return _immutable_json(Path(root) / "run.json", {
        "schema_version": ALARM_SCHEMA, "training_directory": str(Path(training_directory).resolve()),
        **{name: state[name] for name in names}})


def publish_alarm_request(root, export_dir, state):
    """Advertise only a fully published export; never mutate its weight receipt."""
    root, export_dir = Path(root).resolve(), Path(export_dir).resolve()
    if str(root) != state["alarm_policy"]["root"] or export_dir.name.endswith(".incomplete"):
        raise ValueError("Alarm export/root is incomplete or differs from the run")
    receipt = export_dir / "comparison_export.json"
    export = json.loads(receipt.read_text())
    names = ("run_id", "method_id", "stage", "model", "mode", "step", "tiny_model",
             "completed_training", "matrix_sha256", "code_sha256", "tracking", "alarm_policy")
    if any(export.get(name) != state[name] for name in names) or not export.get("files"):
        raise ValueError("Alarm export does not identify the current training snapshot")
    tracking = state["tracking"]
    return _immutable_json(root / "requests" / f"step-{state['step']:06d}.json", {
        "schema_version": ALARM_SCHEMA, "diagnostic_only": True, "promotion_eligible": False,
        **{name: state[name] for name in ("run_id", "method_id", "stage", "model", "mode", "step", "tiny_model")},
        "export_dir": str(export_dir), "checkpoint_identity_sha256": file_sha256(receipt),
        "is_final": state["completed_training"], "alarm_policy": state["alarm_policy"],
        "wandb": {"entity": tracking["entity"], "project": tracking["project"], "run_id": state["run_id"],
                  "enabled": tracking["mode"] in {"online", "shared"}}})
