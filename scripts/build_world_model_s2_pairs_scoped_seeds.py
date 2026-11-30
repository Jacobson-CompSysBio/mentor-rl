#!/usr/bin/env python3
"""Constrain native S2.9 seed expansion to the frozen v2 case framing domain.

Historical diagnostics can generate both framings even when a retained v2 case
allows only one. Filter that explicit input-domain mismatch before execution;
all retained candidates still pass unchanged source and independent validators.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_world_model_s2_pairs_native_seeds as native

builder = native.builder
_original_generator = builder.generator_module
_cases, _filtered = {}, Counter()


def bootstrap():
    inputs, policy, baseline, bundle = native.bootstrap()
    inputs.read({'path': str(Path(__file__))})
    _cases.clear()
    _cases.update({case['case_id']: case for case in bundle['cases']})
    _filtered.clear()
    return inputs, policy, baseline, bundle


def generator_module(number):
    builder.require(number == 9, 'scoped seed extension applies only to family9')
    module = _original_generator(number)

    def production_candidates(case_id, context, *, split):
        allowed = _cases[case_id]['completion']['framing']
        for row in module.production_candidates(case_id, context, split=split):
            if row['metadata']['framing'] not in allowed:
                _filtered[case_id + '/' + row['metadata']['framing']] += 1
                continue
            yield row

    return SimpleNamespace(__file__=module.__file__, __name__=module.__name__,
                           INPUT_PATHS=getattr(module, 'INPUT_PATHS', ()),
                           production_candidates=production_candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', type=int, choices=(9,), default=9)
    parser.add_argument('--candidate-root', type=Path, required=True)
    parser.add_argument('--target-per-case', type=int, default=1024)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    builder.bootstrap = bootstrap
    builder.seed_training_only = native.seed_training_only
    builder.generator_module = generator_module
    report = (builder.check_family(9, output_root=args.candidate_root) if args.check else
              builder.build_family(9, target_per_case=args.target_per_case, output_root=args.candidate_root))
    print(json.dumps({**{key: report[key] for key in
                       ('family', 'build_id', 'candidate_counts', 'pair_count', 'added_rows')},
                     'out_of_spec_framing_candidates_filtered': dict(_filtered)}, indent=2))


if __name__ == '__main__':
    main()
