#!/usr/bin/env python3
"""Publish one validation-alarm panel's headline metrics into the training run's W&B run.

The trainer opens its run in W&B shared mode as the primary writer. Intermediate
panels join as secondary writers and leave its completion state alone. The final
panel takes primary ownership and finishes the run: its snapshot is published
only after training saves its completed exposure receipt. Otherwise a late
secondary upload reopens the finished run and leaves it to time out as crashed.
Generation metrics plot against the snapshot's `generation_global_step`, because
a panel finishes a few hundred updates after its snapshot.

Only the ten metrics in `tracking_values` are sent; the full per-family report
stays in the alarm's local metrics.json. Prompts, targets and generations never
leave the cluster.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.world_model.s2_validation_alarm_v3 import read_json, require

STEP = 'generation_global_step'


def tracking_values(report):
    """Return the snapshot step and the ten tracked metrics for one alarm panel."""
    require(type(report['step']) is int and report['step'] > 0, 'invalid metric step')
    overall = report['groups']['overall']
    failures = overall['failure_counts']
    return {
        STEP: report['step'],
        # Accuracy: overall with its standard error, and each original cohort.
        'generation/structured_accuracy': overall['structured_accuracy_rate'],
        'generation/structured_accuracy_se': overall['structured_accuracy_se'],
        'generation/protected_structured_accuracy': report['groups']['cohort/protected']['structured_accuracy_rate'],
        'generation/revised_structured_accuracy': report['groups']['cohort/editable']['structured_accuracy_rate'],
        'generation/exact_tool_calls': overall['exact_tool_calls_rate'],
        # Failure counts out of the panel's rows, for the failure modes seen in v2-nl and v3.
        'generation/missing_call_rows': failures['missing_call'],
        'generation/wrong_result_rows': failures['wrong_result'],
        'generation/format_error_rows': failures['invalid_assistant_json_or_format'],
        'generation/length_limit_rows': failures['tool_call_length_limit'] + failures['generation_or_context_limit'],
        'generation/alert_count': len(report['alerts']),
    }


def publish(path, *, entity='jail-ai', project='mentor-sft'):
    report = read_json(path)
    values = tracking_values(report)
    require(isinstance(report['run_id'], str) and report['run_id'], 'missing training run identity')
    from dotenv import load_dotenv
    import wandb
    load_dotenv(ROOT / '.env', override=False)
    final = report.get('is_final') is True
    run = wandb.init(entity=entity, project=project, id=report['run_id'], mode='shared',
                     settings=wandb.Settings(x_primary=final, x_label='validation-alarm',
                                             x_update_finish_state=final))
    exit_code = 1
    try:
        run.define_metric(STEP, hidden=True)
        run.define_metric('generation/*', step_metric=STEP)
        run.log(values)
        exit_code = 0
    finally:
        run.finish(exit_code=exit_code)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, required=True)
    parser.add_argument('--entity', default='jail-ai')
    parser.add_argument('--project', default='mentor-sft')
    args = parser.parse_args()
    publish(args.metrics, entity=args.entity, project=args.project)
