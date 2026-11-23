"""Frozen training boundaries for the common family publication pipeline."""

from copy import deepcopy
import io
import json

import pytest

from scripts import build_world_model_s2_family_rollout as build
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def baseline():
    return json.loads(build.BASELINE.read_bytes())


@pytest.fixture(scope='module')
def family_inventory(baseline):
    return build.select_inventory(Inputs(build.ROOT), baseline, 'S2.7', include_protected=True)


def test_inventory_does_not_authorize_protected_or_other_family_rows(baseline, family_inventory):
    protected = next(row['case_id'] for row in family_inventory if row['disposition'] == 'protected')
    for forbidden in (protected, 'S2.8.16', 'S2.8.29'):
        with pytest.raises(ValueError, match='protected, excluded, or outside'):
            build.select_inventory(Inputs(build.ROOT), baseline, 'S2.7', [forbidden])


def test_protected_raw_copy_inventory_covers_the_frozen_family(baseline, family_inventory):
    cases = {case['case_id']: case for case in baseline['cases'] if case['family'] == 'S2.7'}
    assert len(family_inventory) == 14_848
    assert sum(row['disposition'] == 'protected' for row in family_inventory) == 3_072
    assert {row['case_id'] for row in family_inventory} == set(cases)


def test_reader_rejects_modified_training_bytes(baseline, family_inventory):
    record = family_inventory[0]
    path = (build.ROOT / baseline['baseline_manifest']['path']).parent / 'train.jsonl'
    with path.open('rb') as stream:
        stream.seek(record['byte_offset'])
        raw = stream.read(record['byte_length'])
    local = deepcopy(record)
    local['byte_offset'] = 0
    assert build.read_training_row(io.BytesIO(raw), local, 'S2.7')['row_id'] == record['row_id']
    with pytest.raises(ValueError, match='hash differs'):
        build.read_training_row(io.BytesIO(b' ' + raw[1:]), local, 'S2.7')
    with pytest.raises(ValueError, match='selected-family'):
        build.read_training_row(io.BytesIO(raw), local, 'S2.4')
    local['split'] = 'test'
    with pytest.raises(ValueError, match='selected-family'):
        build.read_training_row(io.BytesIO(raw), local, 'S2.7')


@pytest.mark.parametrize('path', [
    'data/world_model_v4/eval/forbidden',
    'data/world_model_v4/corpora/forbidden',
    'data/world_model_v4/eval_runs/forbidden',
    'dashboard/forbidden',
    'data/world_model_v4/diagnostics/s2_v2_baseline',
    'data/world_model_v4/diagnostics/s2_v2_s2_8_rollout',
    'data/world_model_v4/diagnostics/s2_v2_trace_validation/new',
    'data/world_model_v4/diagnostics',
])
def test_unsafe_output_rejected_without_opening_it(path):
    with pytest.raises(ValueError):
        build.output_path(Inputs(build.ROOT), build.ROOT / path)


def test_existing_s2_8_candidate_cannot_enter_new_builder():
    with pytest.raises(ValueError, match='unknown remaining'):
        build.default_output('S2.8')
