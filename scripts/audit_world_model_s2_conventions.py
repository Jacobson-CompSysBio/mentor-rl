#!/usr/bin/env python3
"""Audit the memo's five convention cases using catalog and frozen train rows.

Native edge files are streamed into a query-only projection. Every requested
pair is covered, and membership comes from full endpoint scans. This projection
is sufficient only for these edge-query replays, never for neighbor/path work.
Held-out corpora are hashed as bytes and evaluator directories are forbidden.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.freeze_world_model_s2_baseline import Inputs, SCHEMA as BASELINE_SCHEMA, artifact, digest, encoded, publish, require
from runtime.world_model.s2_conventions_v2 import CASE_IDS, RULES, VERSION, validate_row_conventions
from runtime.world_model.s2_sources import GraphView, LayerGraph, _HEADERS
from runtime.world_model.s2_multiplex import MultiplexRuntime
from runtime.world_model.s2_1_production import _proof, _direction_result
from runtime.world_model.s2_2_corpus import _proofs, _remaining
from runtime.world_model.s2_13_corpus import _plan as layer_plan
from runtime.world_model.s2_11_evidence import _provenance


BASELINE = ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline'
OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v2_conventions'


def catalog_examples(path, view_specs):
    """Read only the five named sections into memory and adapt their JSON blocks."""
    sections, current = {}, None
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            heading = re.match(r'^### (S2\.\d+\.\d+):', line)
            if heading:
                current = heading[1] if heading[1] in CASE_IDS else None
            if current:
                section = sections.setdefault(current, {'line': number, 'lines': []})
                section['lines'].append(line)
    require(set(sections) == set(CASE_IDS), 'catalog convention cases are missing')
    result = []
    for case in CASE_IDS:
        section = sections[case]
        text = ''.join(section['lines'])
        blocks = [json.loads(m[1]) for m in re.finditer(r'```json\s*(.*?)\s*```', text, re.S)]
        user = re.search(r'User:\s*```text\s*(.*?)\s*```', text, re.S)[1]
        reference = list(dict.fromkeys(re.findall(r'ENSG[0-9]{11}', user)))
        require(len(reference) == 2, f'{case}: catalog request pair is not explicit')
        final, observations, steps = None, [], []
        for block in blocks:
            if isinstance(block, list):
                observations.extend(block)
            elif 'continuation_decision' in block:
                final = block
            elif 'operation' in block:
                observations.append(block)
            elif 'tool' in block:
                steps.append({'role': 'assistant', 'tool_call': {'name': block['tool'], 'arguments': block['arguments']}})
            elif 'status' in block:
                require(steps and 'tool_call' in steps[-1], f'{case}: unattached catalog response')
                steps.append({'role': 'tool', 'name': steps[-1]['tool_call']['name'], 'content': block})
        require(final is not None, f'{case}: catalog final answer is missing')
        version = final['provenance']['graph'][0]['graph_version']
        spec = view_specs[version]
        meta = {'catalog_case_id': case, 'gene_ids': reference, 'graph_version': version}
        first_call = next(m['tool_call'] for m in steps if 'tool_call' in m)
        if case.startswith('S2.2.'):
            meta.update(layer_scope={'kind': 'all', 'layer_ids': [], 'layer_family': None},
                        edge_query='any_direction', mode='complete', top_k=None)
        else:
            meta['layer_id'] = first_call['arguments']['layer_id']
            if case.startswith('S2.13.'):
                primary = first_call['arguments']
                meta.update(request={'genes': reference, 'multiplex_id': spec['descriptor']['multiplex_id'],
                                     'layer_id': primary['layer_id'], 'direction': None},
                            question_kind='edge_support', claim='context_predictive_expression',
                            subjects=[deepcopy(o['arguments']) for o in observations] + [deepcopy(primary)],
                            statement=None, graph_claim=None, graph_truth_scope=None)
        row = {'row_id': 'catalog:' + case, 'metadata': meta, 'tools': [], 'messages': [
            {'role': 'harness', 'content': json.dumps({'observations': observations})},
            {'role': 'user', 'content': user}, *steps, {'role': 'assistant', 'content': final}]}
        result.append((row, {'line_start': section['line'], 'section_sha256': digest(text.encode())}))
    return result


def projected_views(specs, rows, inputs, progress):
    """Retain native keys for all audited pairs and full-source query membership."""
    pairs = {frozenset(row['metadata']['gene_ids']) for row in rows}
    genes = set().union(*pairs)
    gene_bytes = {gene.encode() for gene in genes}
    cache, reports, views = {}, [], {}
    for version, spec in specs.items():
        layers = {}
        for layer in spec['descriptor']['layers']:
            path = inputs.path(layer['source_path'])
            key = path, layer['source_sha256'], layer['directed']
            if key not in cache:
                progress(f'Scanning native source {path.name}')
                before = inputs.signature(path)
                hasher, nodes, edges, count = hashlib.sha256(), set(), {}, 0
                with path.open('rb') as stream:
                    header = next(stream, b'')
                    hasher.update(header)
                    require(tuple(header.decode().rstrip('\r\n').split('\t')) in _HEADERS,
                            'unrecognized native edge header')
                    for raw in stream:
                        hasher.update(raw)
                        if not raw.strip():
                            continue
                        fields = raw.rstrip(b'\r\n').split(b'\t')
                        require(len(fields) == 3, 'malformed native edge row')
                        left, right, weight = fields
                        count += 1
                        if left in gene_bytes:
                            nodes.add(left.decode())
                        if right in gene_bytes:
                            nodes.add(right.decode())
                        if left in gene_bytes and right in gene_bytes:
                            source_pair = (left.decode(), right.decode())
                            if frozenset(source_pair) in pairs:
                                native = source_pair if layer['directed'] else tuple(sorted(source_pair))
                                require(native not in edges, 'duplicate queried native edge')
                                edges[native] = json.loads(weight)
                pin = inputs.check_digest(path, hasher.hexdigest(), layer['source_sha256'], before=before)
                cache[key] = edges, frozenset(nodes)
                reports.append({**pin, 'native_rows_scanned': count, 'query_edges_retained': len(edges),
                                'query_members_retained': len(nodes)})
            edges, nodes = cache[key]
            layers[layer['layer_id']] = LayerGraph(layer['layer_id'], layer['directed'], edges, nodes)
        views[version] = GraphView(spec['descriptor']['multiplex_id'], version, layers)
    return views, reports


def request_arguments(row, view):
    meta = row['metadata']
    args = {'multiplex_id': view.multiplex_id, 'gene_ids': list(meta['gene_ids'])}
    if meta['catalog_case_id'].startswith('S2.2.'):
        args.update({key: meta[key] for key in ('layer_scope', 'edge_query', 'mode', 'top_k')})
    else:
        args['layer_id'] = meta['layer_id']
    return args


def replay_row(row, view):
    """Check exact pending calls, native responses, final values, and provenance."""
    meta, messages = row['metadata'], row['messages']
    case, args = meta['catalog_case_id'], request_arguments(row, view)
    runtime = MultiplexRuntime(view)
    observations = [o for m in messages if m['role'] == 'harness'
                    for o in json.loads(m['content']).get('observations', [])]
    successful, failures = 0, 0

    def native_response(operation, selected, observed):
        require(frozenset(selected['gene_ids']) == frozenset(args['gene_ids']), 'replay query pair changed')
        record = observed['provenance']['graph']
        require(len(record) == 1, 'atomic observation must retain one graph record')
        execute = view.get_edge if operation == 'get_edge' else runtime.get_edge_layers
        require(operation in ('get_edge', 'get_edge_layers'), 'unexpected convention-case operation')
        return execute(**selected, evidence_id=record[0]['evidence_id'])

    for observation in observations:
        response = {key: observation[key] for key in ('status', 'result', 'provenance')}
        require(native_response(observation['operation'], observation['arguments'], response) == response,
                'supplied observation differs from pinned native source')
        successful += 1

    def final_proof():
        if case == 'S2.1.37':
            ordinary, used = _proof(view, args, observations)
            return ordinary, _provenance(used)
        if case.startswith('S2.2.'):
            rows, missing, _, provenance = _proofs(runtime, args, observations)
            result = runtime.assemble_result(args['gene_ids'], args['layer_scope'], args['edge_query'],
                                             args['mode'], args['top_k'], rows, missing)
            return result, provenance
        task = {key: meta[key] for key in ('question_kind', 'claim', 'subjects', 'statement',
                                          'graph_claim', 'graph_truth_scope')}
        proof, _ = layer_plan(view, meta['request'], observations, task)
        require(proof.next_arguments is None and proof.issue_code is None, 'final layer proof is incomplete')
        return proof.result, proof.provenance

    for index, message in enumerate(messages):
        if 'tool_call' not in message:
            continue
        call = message['tool_call']
        if case == 'S2.1.37':
            ordinary, _ = _proof(view, args, observations)
            require(ordinary is None, 'unnecessary edge acquisition')
            expected_call = {'name': 'get_edge', 'arguments': args}
        elif case.startswith('S2.2.'):
            pending = _remaining(runtime, args, observations)
            require(pending is not None, 'unnecessary multiplex acquisition')
            expected_call = {'name': 'get_edge_layers', 'arguments': pending}
        else:
            task = {key: meta[key] for key in ('question_kind', 'claim', 'subjects', 'statement',
                                              'graph_claim', 'graph_truth_scope')}
            proof, _ = layer_plan(view, meta['request'], observations, task)
            require(proof.next_arguments is not None, 'unnecessary layer acquisition')
            expected_call = {'name': proof.next_tool, 'arguments': proof.next_arguments}
        require(call == expected_call, 'tool call differs from visible-evidence plan')
        response_message = messages[index + 1]
        require(response_message['role'] == 'tool' and response_message['name'] == call['name'],
                'tool response is detached from call')
        response = response_message['content']
        if response['status'] == 'error':
            require(case == 'S2.2.16' and failures == 0 and response['provenance'] == {'registry': [], 'graph': []}
                    and 'retries_remaining=1' in response.get('message', ''), 'unexpected failed-call behavior')
            next_call = messages[index + 2].get('tool_call')
            require(next_call == call, 'authorized retry changed its arguments')
            failures += 1
        else:
            require(native_response(call['name'], call['arguments'], response) == response,
                    'tool response differs from pinned native source')
            observations.append({'operation': call['name'], 'arguments': call['arguments'], **response})
            successful += 1
    require(failures == (1 if case == 'S2.2.16' else 0), 'retry case lost its required failed call')
    expected, provenance = final_proof()
    if case == 'S2.1.37':
        require(expected is not None, 'final edge proof is incomplete')
        expected = _direction_result(view, args, [expected], 'directionality')
    final = messages[-1]['content']
    require(final['result'] == expected, 'final result differs from native/visible-evidence replay')
    require(final['provenance'] == provenance, 'final provenance differs from original acquisitions')
    facts = validate_row_conventions(row, view)
    return {**facts, 'native_observations_replayed': successful, 'failed_calls_checked': failures,
            'result_sha256': digest(encoded(expected))}


def audit(baseline_dir=BASELINE, output_dir=OUTPUT, *, progress=lambda message: None):
    inputs = Inputs(ROOT)
    baseline_path = inputs.path(Path(baseline_dir) / 'manifest.json')
    baseline, baseline_pin = inputs.json({'path': str(baseline_path)})
    require(baseline['schema_version'] == BASELINE_SCHEMA, 'unsupported baseline receipt')
    require(digest(encoded({k: v for k, v in baseline.items() if k != 'baseline_id'})) == baseline['baseline_id'],
            'baseline receipt identity differs')
    inputs.verify(baseline['policy'])
    inputs.read({'path': 'runtime/world_model/contract.yaml'})
    for pin in baseline['freezer_code_pins']:
        inputs.verify(pin)
    for pin in baseline['historical_dependency_pins']:
        if pin['path'].endswith('.py'):
            inputs.verify(pin)
    corpus = inputs.path(baseline['baseline_manifest']['path']).parent
    inputs.verify(baseline['baseline_manifest'])
    for name, pin in baseline['corpus_files'].items():
        progress(f'Hashing opaque baseline corpus {name}')
        inputs.verify({'path': str(corpus / name), 'sha256': pin['sha256']})
    inputs.verify(baseline['catalog']['full_file'])
    specs = {}
    for source in baseline['source_views']:
        spec, _ = inputs.json(source['manifest'])
        specs[spec['graph_version']] = spec
    catalog = catalog_examples(inputs.path(baseline['catalog']['path']), specs)
    inventory_path = inputs.path(Path(baseline_dir) / 'train_inventory.jsonl')
    inputs.verify({'path': str(inventory_path), 'sha256': baseline['files'][inventory_path.name]['sha256']})
    rows = []
    with inventory_path.open() as inventory, inputs.path(corpus / 'train.jsonl').open('rb') as stream:
        for line in inventory:
            record = json.loads(line)
            if record['case_id'] not in CASE_IDS:
                continue
            require(record['stage'] == 'S2' and record['disposition'] == 'editable', 'audit case is not editable')
            stream.seek(record['byte_offset'])
            raw = stream.read(record['byte_length'])
            require(digest(raw) == record['raw_row_sha256'], 'frozen training row differs')
            row = json.loads(raw)
            require(row['row_id'] == record['row_id'] and row['metadata']['catalog_case_id'] == record['case_id'],
                    'inventory and training identity differ')
            rows.append((row, {'raw_row_sha256': record['raw_row_sha256']}))
    expected_counts = {entry['case_id']: entry['training_rows'] for entry in baseline['cases']
                       if entry['case_id'] in CASE_IDS}
    require(dict(Counter(row['metadata']['catalog_case_id'] for row, _ in rows)) == expected_counts,
            'audited training case counts differ from baseline')
    views, native_sources = projected_views(specs, [row for row, _ in [*rows, *catalog]], inputs, progress)
    output = inputs.path(output_dir)
    require(not corpus.is_relative_to(output) and not output.is_relative_to(corpus)
            and not baseline_path.is_relative_to(output), 'audit output overlaps baseline inputs')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-conventions-', dir=output.parent) as temporary:
        staging = Path(temporary)
        summaries = {case: {'training_rows_checked': 0, 'catalog_examples_checked': 0,
                            'descending_reference_rows': 0, 'issues': []} for case in CASE_IDS}
        with (staging / 'row_checks.jsonl').open('wb') as destination:
            for source, examples in (('catalog', catalog), ('train', rows)):
                for row, identity in examples:
                    case = row['metadata']['catalog_case_id']
                    item = {'source': source, 'row_id': row['row_id'], 'case_id': case, **identity}
                    try:
                        facts = replay_row(row, views[row['metadata']['graph_version']])
                        item.update(passed=True, **facts)
                        if source == 'train':
                            summaries[case]['descending_reference_rows'] += int(facts['descending_reference'])
                    except (ValueError, KeyError, TypeError, IndexError) as error:
                        item.update(passed=False, issue=str(error))
                        summaries[case]['issues'].append({'source': source, 'row_id': row['row_id'], 'issue': str(error)})
                    summaries[case]['catalog_examples_checked' if source == 'catalog' else 'training_rows_checked'] += 1
                    destination.write(encoded(item))
        issue_count = sum(len(s['issues']) for s in summaries.values())
        inputs.assert_unchanged()
        code_paths = (Path(__file__).resolve(), ROOT / 'runtime/world_model/s2_conventions_v2.py',
                      ROOT / 'runtime/world_model/contract.yaml')
        report = {'schema_version': 'mentor-rl-s2-convention-audit-v2', 'convention_version': VERSION,
                  'baseline': baseline_pin, 'baseline_id': baseline['baseline_id'], 'rules': RULES,
                  'status': 'consistent' if not issue_count else 'requires_review', 'issue_count': issue_count,
                  'gold_changes_required': False if not issue_count else None,
                  'cases': summaries, 'native_sources': native_sources,
                  'source_projection': 'All audited pairs and full-source membership of queried genes; not a full neighbor/path graph.',
                  'files': {'row_checks.jsonl': artifact(staging / 'row_checks.jsonl')},
                  'verified_input_pins': [{'path': inputs.name(path), 'sha256': value}
                                          for path, value in sorted(inputs.verified.items(), key=lambda item: inputs.name(item[0]))],
                  'audit_code_pins': [{'path': str(path.relative_to(ROOT)), 'sha256': digest(path.read_bytes())} for path in code_paths],
                  'corpus_modified': False, 'evaluator_bodies_parsed': False, 'jobs_submitted': False}
        report['audit_id'] = digest(encoded(report))
        (staging / 'manifest.json').write_bytes(encoded(report))
        publish(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, default=BASELINE)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        report = audit(args.baseline_dir, args.output_dir,
                       progress=lambda message: print(message, file=sys.stderr, flush=True))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f'Convention audit failed: {error}\n')
    print(json.dumps({key: report[key] for key in ('audit_id', 'status', 'issue_count', 'gold_changes_required', 'cases')}, indent=2))
    return 0 if report['status'] == 'consistent' else 1


if __name__ == '__main__':
    raise SystemExit(main())
