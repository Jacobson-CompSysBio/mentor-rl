"""Render S2 v3 reasoning for validation rows.

Validation reasoning must use the same convention as the corpus being trained
(AGENTS.md). Each family's pinned v3 training route, `s2_N_reasoning_v3.adapt_row`,
already compiles an execution plan from a row's own trajectory, checks it
independently, renders reasoning for every assistant turn, and replays the row
through the family's native production validator. Those modules are pinned by
hash in the v3 corpus and training config, so this route calls them unchanged:

* every input row must be labeled 'validation'; train and test rows are rejected;
* the pinned `adapt_row` runs on a copy whose metadata split alone reads 'train',
  because its authoring checks assert that label;
* while it runs, the family's native row validator is redirected to check the
  same row with its real 'validation' label, so the row is still checked against
  the validation wording bank and the validation gene group;
* the returned row gets its 'validation' label back.

S2.1 also parses the literal request against the pinned request bank's train
templates; for validation rows it parses against the same bank's validation
templates instead.

Validation rows whose trajectories have a shape the pinned training route was
never reviewed for are identified by `unsupported_reason`; they are not
re-rendered and keep their original reasoning.

Questions, tool calls, tool responses, and final answers stay byte-identical;
only assistant `thinking` text changes. Execution plans carry the training-route
label; the published row does not.
"""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import lru_cache, partial
import hashlib
import importlib
import json
from pathlib import Path
import re
from string import Formatter

ROOT = Path(__file__).resolve().parents[2]
VALIDATION = 'validation'

# Where each family's pinned adapt_row looks up its native row validator:
# its own module ('reasoning') or its v2 execution module ('execution').
NATIVE_VALIDATORS = {
    'S2.1': ('reasoning', 'validate_row'), 'S2.3': ('reasoning', 'validate_row'),
    'S2.4': ('reasoning', 'validate_row'),
    **{f'S2.{n}': ('execution', '_validate_source_row') for n in (2, 5, 6, 7, 8, 9, 10, 11, 12, 13)},
}

S2_7_14_SCHEDULE = ('S2.7.14 training rows all make one failing later-page call; its validation rows first '
                    'fetch a resolved page or use another page size, and the pinned S2.7 rollout accepts only '
                    'the reviewed training fault and paging schedule.')
S2_7_OVERLAP = ('No S2.7 training row uses overlapping pages; the pinned S2.7 validator accepts '
                'overlap=0 transports only.')


def unsupported_reason(row):
    """Why the pinned training route cannot replay this validation row, or None."""
    meta = row['metadata']
    if meta.get('catalog_case_id') == 'S2.7.14':
        return S2_7_14_SCHEDULE
    if meta.get('question_family') == 'S2.7' and (meta.get('transport') or {}).get('overlap', 0) != 0:
        return S2_7_OVERLAP
    return None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _relabel(row, before, after):
    require(row['metadata'].get('split') == before, f'expected a row labeled {before!r}')
    labeled = deepcopy(row)
    labeled['metadata']['split'] = after
    return labeled


def training_label(row):
    """Return a copy of a validation row whose metadata split reads 'train'."""
    return _relabel(row, VALIDATION, 'train')


def validation_label(row):
    """Restore the 'validation' label on a copy made by `training_label`."""
    return _relabel(row, 'train', VALIDATION)


def family_module(family):
    return importlib.import_module(f"runtime.world_model.s2_{family.split('.')[1]}_reasoning_v3")


def prepare_context(family, baseline, bundle):
    """Load the family's pinned source context (S2.4 keeps its loader on the execution module)."""
    reasoning = family_module(family)
    loader = getattr(reasoning, 'prepare_context', None) or reasoning.execution.prepare_context
    return loader(baseline, bundle)


@lru_cache(maxsize=1)
def _s2_1_validation_patterns():
    """Mirror `s2_1_trace_rollout_v2._patterns` with the pinned bank's validation templates."""
    contract = json.loads((ROOT / 'runtime/world_model/s2_1_production_v1.json').read_bytes())
    raw = (ROOT / contract['request_bank']['path']).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == contract['request_bank']['sha256'], 'pinned request bank changed')
    patterns = []
    for kind, templates in json.loads(raw)[VALIDATION].items():
        for template in templates:
            chunks = []
            for literal, field, _, _ in Formatter().parse(template):
                chunks.append(re.escape(literal))
                if field:
                    chunks.append('(?P<' + field + '>.+?)')
            patterns.append((kind, re.compile(''.join(chunks))))
    return patterns


def _check_validation_row(original):
    """Make a native row validator check the real validation row, not its train-labeled copy."""
    def check(row, context, *args, **kwargs):
        return original(validation_label(row), context, *args, **kwargs)
    return check


@contextmanager
def _replaced(owner, name, replacement):
    original = getattr(owner, name)
    setattr(owner, name, replacement(original))
    try:
        yield
    finally:
        setattr(owner, name, original)


def adapt_row(family, row, context, bundle, cache):
    """Return (validation row with v3 reasoning, execution plan) for one validation row."""
    reasoning = family_module(family)
    require(row['metadata'].get('question_family') == family, f'{family} validation row required')
    require(unsupported_reason(row) is None, 'row is not supported by this route')
    where, name = NATIVE_VALIDATORS[family]
    with ExitStack() as stack:
        stack.enter_context(_replaced(reasoning if where == 'reasoning' else reasoning.execution,
                                      name, _check_validation_row))
        if family == 'S2.1':
            stack.enter_context(_replaced(reasoning.execution, '_patterns', lambda _: _s2_1_validation_patterns))
        revised, plan = reasoning.adapt_row(training_label(row), context, bundle, cache)
    return validation_label(revised), plan


ADAPTERS = {family: partial(adapt_row, family) for family in NATIVE_VALIDATORS}
