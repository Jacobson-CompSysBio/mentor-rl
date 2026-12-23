"""Render S4 seeds with visible-evidence reasoning at the released S3 v1 depth.

Walk values come from the pinned seed receipts. Derived answers are recomputed
from the observation payloads. Sampling labels never enter the model prompt.
"""

from fractions import Fraction
import hashlib

from .contract import CONTRACT_VERSION, ROW_SCHEMA, TOOLS, system_prompt
from ..source_foundation import canonical, fingerprint


def names(genes):
    return ", ".join(genes) or "none"


def scope_text(scope):
    return "all layers" if scope == "all" else names(scope)


def rank_reason(entries):
    return ". ".join(f"{row['gene']} has rank {row['rank']} and score {row['score']}" for row in entries) + "."


def support_reason(rows):
    return " ".join(f"{r['gene']} has {r['rank']} {'<' if r['rank'] < r['cutoff'] else '>='} "
                    f"{r['cutoff']}, so it is {'supported' if r['rank'] < r['cutoff'] else 'unsupported'}."
                    for r in rows)


class Trace:
    def __init__(self, seed, config, contexts, layers):
        self.seed, self.config, self.contexts, self.layers = seed, config, contexts, layers
        self.context = contexts[seed['multiplex_id'], seed['split']]
        self.messages, self.observations = [], []
        self.provenance = {"registry": [], "graph": []}
        self.sequence = 0

    def call(self, name, args, result, thinking=None, *, prior=False, cite=True, status="resolved"):
        cid = args.get("multiplex_id", self.seed["multiplex_id"])
        args = {"multiplex_id": cid, **args}
        context = self.contexts[cid, self.seed["split"]]
        self.sequence += 1
        evidence_id = "ev_s4_" + fingerprint([self.seed['type'], self.seed['split_unit'], self.sequence])[:24]
        evidence = {"multiplex_id": cid, "graph_version": context['graph_version'],
                    "layer_scope": args.get('layer_scope', 'all'), "evidence_id": evidence_id}
        response = {"status": status, "provenance": {"registry": [], "graph": [evidence]}, "result": result}
        if prior:
            self.observations.append({"operation": name, "arguments": args, **response})
        else:
            self.messages.extend([{"role": "assistant", "thinking": thinking,
                                   "tool_call": {"name": name, "arguments": args}},
                                  {"role": "tool", "name": name, "content": response}])
        if cite:
            self.provenance['graph'].append(evidence)
        return result

    def walk(self, seeds, scope, evidence, thinking=None, *, queries=None, k=None, neighborhood=False,
             prior=False, cite=True):
        args = {"seed_gene_ids": seeds, "layer_scope": scope}
        if neighborhood:
            args['neighborhood_limit'] = self.config['sampling']['listed_neighborhood_cap']
            result = {"cutoff": evidence['walk']['cutoff'],
                      "gene_ids": [row['gene'] for row in evidence['genes']], "complete": True}
        elif k is not None:
            args['top_k'] = k
            result = {"top": evidence['top'], "reachable_count": evidence['walk']['reachable'],
                      "ranked_count": evidence['walk']['ranked_genes']}
        else:
            args['query_gene_ids'] = queries
            result = {"genes": evidence['genes'], "cutoff": evidence['walk']['cutoff']}
        return self.call('rwr', args, result, thinking, prior=prior, cite=cite)

    def vector(self, genes, result, thinking, *, percentile=False):
        return self.call('compare_rank_vectors', {"gene_ids": genes, "metric": self.config['rules']['vector_metric'],
                         "include_context_percentile": percentile}, result, thinking)

    def finish(self, question, reason, result, summary, *, blocked=None):
        def graph(context):
            selected = set(context['backbone_layers'] + context['pen_layers'])
            return {"multiplex_id": context['multiplex_id'], "graph_version": context['graph_version'],
                    "layers": [{"layer_id": name, "directed": layer['directed']}
                               for name, layer in self.layers.items() if name in selected]}
        harness = {"active_graph": graph(self.context), "walk": {key: value for key, value in self.config['walk'].items() if key != "rwr_program"},
                   "observations": self.observations}
        if self.seed['type'] == 'S4.7.2' and self.seed['stratum'] == 'context':
            cid = self.seed['subjects']['second']['context']
            harness['other_graphs'] = [graph(self.contexts[cid, self.seed['split']])]
        answer = {"status": "not_found" if blocked else "resolved", "provenance": self.provenance,
                  "result": result, "continuation_decision": "defer" if blocked else "stop",
                  "blocked_reason": blocked, "summary": summary}
        prompt = system_prompt(self.config['rules'])
        row_id = 's4-' + fingerprint([self.seed['type'], self.seed['split_unit'], self.seed['graph_version']])[:24]
        return {"row_id": row_id, "messages": [{"role": "system", "content": prompt},
                {"role": "harness", "content": canonical(harness)}, {"role": "user", "content": question},
                *self.messages, {"role": "assistant", "thinking": reason, "content": answer}], "tools": TOOLS,
                "metadata": {"schema_version": ROW_SCHEMA, "split": self.seed['split'],
                "question_family": self.seed['type'].rsplit('.', 1)[0], "catalog_case_id": self.seed['type'],
                "stratum": self.seed['stratum'], "split_unit": self.seed['split_unit'],
                "multiplex_id": self.seed['multiplex_id'], "graph_version": self.seed['graph_version'],
                "lattice_context": {key: self.context[key] for key in ('anatomy', 'cell_type', 'subtype', 'pen_layers')},
                "ensembl_release": self.config['registry']['ensembl_release'],
                "tool_contract_version": CONTRACT_VERSION, "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "supervision": "current_turn_assistant_only", "identifier_form": "id",
                "sampling": self.seed['sampling'], "source_seed_sha256": fingerprint(self.seed)}}


def render(seed, config, contexts, layers):
    trace = Trace(seed, config, contexts, layers)
    kind, subjects, evidence = seed['type'], seed['subjects'], seed['evidence']
    rules = config['rules']
    seeds, scope = subjects.get('seeds', []), subjects.get('layers', 'all')
    walk_plan = f"I will walk from {names(seeds)} using {scope_text(scope)}."
    context = seed['multiplex_id']
    blocked = None

    if kind == 'S4.1.1':
        target = subjects['target']
        question = f"Using {scope_text(scope)}, what rank and score does {target} get from {names(seeds)}?"
        output = trace.walk(seeds, scope, evidence | {'genes': [evidence['target']]},
                            walk_plan + f" I need the entry for {target}.", queries=[target])
        result = output['genes'][0]
        reason = rank_reason([result])
        summary = f"{target} ranks {result['rank']} with score {result['score']}."

    elif kind == 'S4.1.2':
        genes = subjects['genes']
        question = f"What is the Spearman distance between the walk vectors for {names(genes)}?"
        result = trace.vector(genes, {'metric': subjects['metric'], 'lower_is_closer': True, 'value': evidence['value']},
                              f"Each of {names(genes)} defines a single-gene walk in this context. I need their Spearman distance.")
        reason = f"The returned Spearman distance is {result['value']}. Lower values mean closer walk vectors."
        summary = f"The Spearman distance is {result['value']}."

    elif kind == 'S4.1.3':
        earlier, asked = subjects['earlier'], subjects['asked']
        sufficient = earlier['seeds'] == asked['seeds'] and earlier['layers'] == asked['layers']
        output = trace.walk(earlier['seeds'], earlier['layers'], evidence['earlier'], queries=earlier['genes'],
                            prior=True, cite=sufficient)
        question = (f"Using {scope_text(asked['layers'])}, what rank and score does {asked['gene']} have from "
                    f"{names(asked['seeds'])}? Reuse a matching saved entry.")
        if sufficient:
            result = next(row for row in output['genes'] if row['gene'] == asked['gene'])
            reason = (f"The saved observation matches this graph, seeds {names(asked['seeds'])} and "
                      f"scope {scope_text(asked['layers'])}. " + rank_reason([result]))
        else:
            changed = 'seed set' if earlier['seeds'] != asked['seeds'] else 'layer scope'
            plan = (f"The saved result uses seeds {names(earlier['seeds'])} in {scope_text(earlier['layers'])}. "
                    f"The requested {changed} differs. I need {asked['gene']} from seeds {names(asked['seeds'])} "
                    f"in {scope_text(asked['layers'])}.")
            output = trace.walk(asked['seeds'], asked['layers'], evidence['asked'] | {'genes': [evidence['asked']['gene']]},
                                plan, queries=[asked['gene']])
            result = output['genes'][0]
            reason = "The new entry matches the requested walk. " + rank_reason([result])
        summary = f"{asked['gene']} ranks {result['rank']} with score {result['score']} in the requested walk."

    elif kind == 'S4.1.4':
        target = subjects['target']
        question = f"Using all layers, give the rank and score of {target} from seeds {names(seeds)}."
        output = trace.call('rwr', {'seed_gene_ids': seeds, 'layer_scope': scope, 'query_gene_ids': [target]},
                            {'evaluated': False, 'outside_gene_ids': evidence['outside_genes']},
                            walk_plan + f" I will query {target} with the full requested seed set.", status='not_found')
        outside = names(output['outside_gene_ids'])
        reason = (f"The tool reports {outside} outside the context universe and leaves this query unevaluated. "
                  "The requested rank and score are unavailable. The answer must retain the unavailable IDs.")
        result = {'gene': target, 'rank': None, 'score': None, 'outside_gene_ids': output['outside_gene_ids']}
        blocked = f"The query requires context membership for {outside}."
        summary = f"The rank query is unavailable because {outside} is outside this context."

    elif kind in ('S4.2.1', 'S4.2.3'):
        genes = subjects['genes']
        question = (f"Compare {names(genes)} in the walk from {names(seeds)} using {scope_text(scope)}. "
                    "Give both ranks and scores, reachability, and the closer gene when both are reachable.")
        output = trace.walk(seeds, scope, evidence, walk_plan + f" I will query {names(genes)} together and check their scores.", queries=genes)
        entries = output['genes']
        result = {'genes': [row | {'reachable': row['score'] > 0} for row in entries], 'closer_gene': None}
        reason = rank_reason(entries)
        if all(row['score'] > 0 for row in entries):
            closest = min(entries, key=lambda row: row['rank'])
            result['closer_gene'] = closest['gene']
            reason += f" Both scores are positive. The smaller rank belongs to {closest['gene']}, making it closer."
            summary = f"{closest['gene']} is closer in the requested walk."
        else:
            unreachable = [row['gene'] for row in entries if row['score'] == 0]
            reason += f" The zero-score entries {names(unreachable)} are unreachable. The two-gene ordering is unavailable."
            summary = f"Unreachable targets are {names(unreachable)}."

    elif kind == 'S4.2.2':
        anchor, genes = subjects['anchor'], subjects['genes']
        question = f"Which of {names(genes)} has a walk vector closer to {anchor} by Spearman distance? Give both values."
        values = []
        plan = f"I need each candidate's Spearman distance to {anchor} in this graph. I will query {genes[0]} first."
        for row in evidence['values']:
            output = trace.vector([anchor, row['gene']], {'value': row['value'], 'lower_is_closer': True}, plan)
            values.append({'gene': row['gene'], 'value': output['value']})
            plan = f"The distance to {row['gene']} is {output['value']}. I still need the distance from {anchor} to {genes[1]}."
        closest = min(values, key=lambda row: row['value'])
        result = {'metric': subjects['metric'], 'lower_is_closer': True, 'values': values, 'closer_gene': closest['gene']}
        reason = " ".join(f"{row['gene']} has distance {row['value']}." for row in values)
        reason += f" Smaller distance means closer, so {closest['gene']} is closer to {anchor}."
        summary = f"{closest['gene']} has the smaller Spearman distance to {anchor}."

    elif kind in ('S4.3.1', 'S4.3.4'):
        k = subjects['k']
        question = (f"Give up to {k} highest-ranked reachable non-seed genes from {names(seeds)} using "
                    f"{scope_text(scope)}. Include ranks, scores, the reachable count and whether the requested retrieval is complete.")
        output = trace.walk(seeds, scope, evidence, walk_plan + f" I will request up to {k} reachable non-seed genes.", k=k)
        result = {'top': output['top'], 'reachable_count': output['reachable_count'], 'complete': True}
        count = len(output['top'])
        reason = f"The tool reports {output['reachable_count']} reachable non-seed genes and returns {count}. "
        if count:
            reason += "The returned order is " + ", ".join(f"{row['gene']} at rank {row['rank']}" for row in output['top']) + ". "
        reason += f"The requested count is min({k}, {output['reachable_count']}) = {min(k, output['reachable_count'])}, which matches the list."
        summary = f"The complete requested retrieval contains {count} reachable genes."

    elif kind == 'S4.3.2':
        candidates = subjects['candidates']
        question = f"Rank the candidates {names(candidates)} against seeds {names(seeds)} using all layers. Give ranks and scores."
        lookup = {row['gene']: row for row in evidence['ranked']}
        output = trace.walk(seeds, scope, evidence | {'genes': [lookup[g] for g in candidates]},
                            walk_plan + " I will query every candidate and then sort their walk ranks.", queries=candidates)
        ranked = sorted(output['genes'], key=lambda row: (row['rank'], row['gene']))
        result = {'ranked': ranked}
        reason = "The candidate order by walk rank is " + ", ".join(f"{row['gene']} ({row['rank']})" for row in ranked) + ". "
        reason += "Each candidate keeps its runtime score and full-walk rank."
        summary = f"The {len(ranked)} candidates are ordered by increasing walk rank."

    elif kind == 'S4.3.3':
        anchor, k = subjects['anchor'], subjects['k']
        question = f"Give the {k} other genes whose walk vectors are closest to {anchor} by Spearman distance, with values."
        output = trace.call('compare_rank_vectors', {'anchor_gene_id': anchor, 'metric': subjects['metric'], 'top_k': k},
                            {'closest': evidence['closest'], 'lower_is_closer': True},
                            f"I need the {k} smallest Spearman distances to {anchor}, excluding the anchor itself.")
        result = {'metric': subjects['metric'], **output}
        reason = "The nearest vectors are " + ", ".join(f"{r['gene']} ({r['value']})" for r in output['closest']) + ". "
        reason += f"They are in increasing distance order and supply the requested {k} other genes."
        summary = f"The {k} nearest vectors to {anchor} are listed with Spearman distances."

    elif kind == 'S4.4.1':
        candidates = subjects['candidates']
        question = f"Which of {names(candidates)} fall inside the all-layer elbow neighborhood from {names(seeds)}? Give the cutoff and both groups."
        output = trace.walk(seeds, scope, evidence, walk_plan + " I need each candidate's rank and the runtime cutoff.", queries=candidates)
        cutoff = output['cutoff']
        retained = [r['gene'] for r in sorted(output['genes'], key=lambda r: (r['rank'], r['gene'])) if r['rank'] < cutoff]
        excluded = [r['gene'] for r in output['genes'] if r['rank'] >= cutoff]
        result = {'cutoff': cutoff, 'retained': retained, 'excluded': excluded}
        reason = f"The runtime cutoff is {cutoff}. " + " ".join(
            f"{r['gene']} has rank {r['rank']} {'<' if r['rank'] < cutoff else '>='} {cutoff}, "
            f"so it is {'inside' if r['rank'] < cutoff else 'outside'}." for r in output['genes'])
        reason += f" This partitions all {len(candidates)} candidates into {len(retained)} retained and {len(excluded)} excluded."
        summary = f"At cutoff {cutoff}, {len(retained)} candidates are inside and {len(excluded)} are outside."

    elif kind == 'S4.4.2':
        gene = subjects['gene']
        question = f"Is {gene} inside the all-layer neighborhood from {names(seeds)}? Give its rank, cutoff and inside or outside band."
        output = trace.walk(seeds, scope, evidence | {'genes': [evidence['gene']]},
                            walk_plan + f" I will compare {gene}'s rank to this walk's cutoff and band boundaries.", queries=[gene])
        rank, cutoff = output['genes'][0]['rank'], output['cutoff']
        first, second = (n * cutoff for n in rules['band_multiples'])
        if rank < cutoff:
            label, calculation = 'inside', f"{rank} < {cutoff}"
        elif rank < first:
            label, calculation = 'just_beyond', f"{cutoff} <= {rank} < {rules['band_multiples'][0]} × {cutoff} = {first}"
        elif rank < second:
            label, calculation = 'moderately_beyond', f"{rules['band_multiples'][0]} × {cutoff} = {first} <= {rank} < {rules['band_multiples'][1]} × {cutoff} = {second}"
        else:
            label, calculation = 'far_beyond', f"{rank} >= {rules['band_multiples'][1]} × {cutoff} = {second}"
        result = {'gene': gene, 'rank': rank, 'cutoff': cutoff, 'band': label}
        reason = f"The rank is {rank} and cutoff is {cutoff}. Since {calculation}, the classification is {label}."
        summary = f"{gene} is {label} at rank {rank} against cutoff {cutoff}."

    elif kind == 'S4.4.3':
        first, second = subjects['seed_sets']
        question = f"Compare the all-layer elbow neighborhoods of {names(first)} and {names(second)}. Give their sizes in order, shared IDs and Jaccard overlap."
        a = trace.walk(first, scope, evidence['neighborhoods'][0],
                       f"I need complete neighborhoods for both seed sets in this graph. I will retrieve the one from {names(first)} first.", neighborhood=True)
        b = trace.walk(second, scope, evidence['neighborhoods'][1],
                       f"The first complete list has {len(a['gene_ids'])} genes below cutoff {a['cutoff']}. "
                       f"I will obtain the complete list from {names(second)} before computing overlap.", neighborhood=True)
        shared = sorted(set(a['gene_ids']) & set(b['gene_ids']))
        n, m, intersection = len(a['gene_ids']), len(b['gene_ids']), len(shared)
        union = n + m - intersection
        result = {'sizes': [n, m], 'shared': shared, 'jaccard': intersection / union}
        reason = (f"Both lists are complete. Their intersection contains {intersection} genes, {names(shared)}. "
                  f"The union has {n} + {m} − {intersection} = {union} genes. "
                  f"Jaccard is {intersection} / {union} = {result['jaccard']}.")
        summary = f"The neighborhoods share {intersection} genes with Jaccard overlap {result['jaccard']}."

    elif kind.startswith('S4.5.'):
        members = subjects['members']
        requests = {'S4.5.1': 'Which member is least supported? Give its leave-one-out rank.',
                    'S4.5.2': 'Which members should be dropped? Give every leave-one-out rank and the drop set.',
                    'S4.5.3': 'Are there members to drop? Give every leave-one-out rank and the drop set.',
                    'S4.5.4': 'Does the set qualify as a module? Give the supported count and member count.'}
        question = f"For the set {names(members)}, check leave-one-out support using all layers. " + requests[kind]
        rows = [{key: row[key] for key in ('gene', 'rank', 'cutoff')} for row in evidence['support']]
        output = trace.call('rwr_loe', {'member_gene_ids': members, 'layer_scope': 'all'}, {'ranks': rows},
                            f"For each of the {len(members)} members, I need its rank from a walk seeded by the other "
                            f"{len(members) - 1} members. Each held-out rank is paired with that walk's cutoff.")
        rows = output['ranks']
        reason = support_reason(rows)
        if kind == 'S4.5.1':
            least = max(rows, key=lambda row: row['rank'])
            result = {'least_supported_gene': least['gene'], 'rank': least['rank']}
            reason += f" The largest rank is {least['rank']} for {least['gene']}, making it least supported."
            summary = f"{least['gene']} is least supported at leave-one-out rank {least['rank']}."
        elif kind == 'S4.5.4':
            supported = sum(r['rank'] < r['cutoff'] for r in rows)
            share = Fraction(rules['module_min_supported_share'])
            needed = -(-len(rows) * share.numerator // share.denominator)
            module = supported >= needed
            result = {'module': module, 'supported_count': supported, 'member_count': len(rows)}
            reason += (f" There are {supported} supported members of {len(rows)}. The {share} rule requires "
                       f"ceil({len(rows)} × {share}) = {needed}. Since {supported} "
                       f"{'reaches' if module else 'falls below'} {needed}, the set {'qualifies' if module else 'fails'}." )
            summary = f"The set {'qualifies' if module else 'fails'} as a module with {supported} of {len(rows)} members supported."
        else:
            drop = [r['gene'] for r in rows if r['rank'] >= r['cutoff']]
            result = {'ranks': [{'gene': r['gene'], 'rank': r['rank']} for r in rows], 'drop': drop}
            reason += f" The drop set is {names(drop)}." if drop else " Every member passes, so the drop set is empty."
            summary = f"{len(drop)} of {len(rows)} members fail their leave-one-out cutoff."

    elif kind in ('S4.6.1', 'S4.6.3'):
        target = subjects['target']
        removal_kind = 'layer' if kind == 'S4.6.1' else 'node'
        removed = subjects['removed_' + removal_kind]
        question = (f"Remove {removal_kind} {removed}. How does {target}'s rank from seeds {names(seeds)} change "
                    f"across all layers? Give before and after ranks and the {rules['proximity_tolerance']} proximity class.")
        plan = f"I will compare the same seeds and target with {removal_kind} {removed} removed."
        if removal_kind == 'node':
            question += ' Give after minus before as the signed shift, excluding the removed node in both ranks.'
            plan += f" Both target ranks must exclude {removed} so their rank basis matches."
        output = {'before': evidence['before']['target'], 'after': evidence['after']['target'],
                  'rank_tolerance': rules['proximity_tolerance']}
        if removal_kind == 'node':
            output['rank_excluded_gene_ids'] = [removed]
        output = trace.call('rwr_perturbation', {'seed_gene_ids': seeds, 'layer_scope': scope,
                            'target_gene_id': target, 'removal': {'kind': removal_kind, 'id': removed}}, output, plan)
        before, after = output['before']['rank'], output['after']['rank']
        tolerance = Fraction(str(output['rank_tolerance']))
        lower, upper = Fraction(before) / tolerance, before * tolerance
        change = 'unchanged' if lower <= after <= upper else 'closer' if after < before else 'farther'
        result = {'before_rank': before, 'after_rank': after, 'change': change}
        reason = (f"The comparable ranks are {before} before and {after} after. The unchanged interval is "
                  f"[{before}/{tolerance}, {before}×{tolerance}] = [{lower}, {upper}], inclusive. "
                  f"The after rank {after} {'is within' if change == 'unchanged' else 'is below' if change == 'closer' else 'is above'} "
                  f"this interval, so the proximity class is {change}.")
        if removal_kind == 'node':
            result['rank_shift'] = after - before
            reason += f" The signed shift is {after} − {before} = {after - before}."
        summary = f"Removing {removed} changes the comparable rank from {before} to {after}, classified {change}."

    elif kind == 'S4.6.2':
        question = f"Which seed in {names(seeds)} changes the all-layer elbow neighborhood most when removed? Give every seed's Jaccard overlap."
        output = trace.call('rwr_perturbation', {'seed_gene_ids': seeds, 'layer_scope': scope,
                            'removal': {'kind': 'seed', 'gene_ids': seeds}}, {'removals': evidence['removals']},
                            "I need each single-seed removal compared independently with the original seed set. "
                            "The removed seed is excluded from both neighborhoods before comparing Jaccard overlaps.")
        rows = output['removals']
        least = min(rows, key=lambda row: row['overlap'])
        result = {'most_changed_seed': least['seed'], 'overlaps': [{'seed': r['seed'], 'jaccard': r['overlap']} for r in rows]}
        reason = " ".join(f"Removing {r['seed']} gives overlap {r['overlap']}." for r in rows)
        reason += f" The smallest overlap is {least['overlap']} for {least['seed']}, which changes the neighborhood most."
        summary = f"Removing {least['seed']} changes the neighborhood most, with Jaccard overlap {least['overlap']}."

    elif kind == 'S4.7.1':
        question = f"Classify the Spearman distance between {names(subjects['genes'])} for this context. Give its value, percentile and class."
        output = trace.vector(subjects['genes'], {key: evidence[key] for key in ('value', 'percentile', 'lower_is_closer', 'percentile_classes')},
                              "I need the pair's Spearman distance and its percentile among all distinct gene pairs of this context.", percentile=True)
        low, high = output['percentile_classes']
        percentile = output['percentile']
        label = 'close' if percentile < low else 'far' if percentile > high else 'typical'
        calculation = f'{percentile} < {low}' if label == 'close' else f'{percentile} > {high}' if label == 'far' else f'{low} <= {percentile} <= {high}'
        result = {'metric': subjects['metric'], 'value': output['value'], 'percentile': percentile, 'class': label}
        reason = f"The distance is {output['value']} at context percentile {percentile}. Since {calculation}, the class is {label}."
        summary = f"This pair is {label} at context percentile {percentile}."

    elif kind == 'S4.7.2':
        for label in ('first', 'second'):
            subject = subjects[label]
            output = {'genes': [evidence[label]['gene']], 'cutoff': evidence[label]['walk']['cutoff']}
            trace.call('rwr', {'multiplex_id': subject['context'], 'seed_gene_ids': subject['seeds'],
                       'layer_scope': subject['layers'], 'query_gene_ids': [subject['gene']]}, output, prior=True)
        first, second = subjects['first'], subjects['second']
        question = 'Compare the two saved observations. Which of context, requested layer scope or seed set differs? Explain any different target ranks.'
        differing = [name for name in ('context', 'layers', 'seeds') if first[name] != second[name]]
        field_names = {'context': 'context', 'layers': 'scope', 'seeds': 'seed_set'}
        differs = field_names[differing[0]] if differing else None
        result = {'differs_in': differs}
        descriptions = []
        for label in ('first', 'second'):
            subject, value = subjects[label], evidence[label]['gene']
            descriptions.append(f"The {label} observation uses {subject['context']}, seeds {names(subject['seeds'])}, "
                                f"and {scope_text(subject['layers'])}. It ranks {value['gene']} at {value['rank']}.")
        reason = ' '.join(descriptions)
        reason += f" The {differs} differs, so these are distinct walks." if differs else ' The context, seed set and scope match. The rank entries describe different targets in that walk.'
        summary = f"The observations differ in {differs}." if differs else 'The same walk reports ranks for two different targets.'

    else:
        raise ValueError(f'Unsupported S4 type {kind}')
    return trace.finish(f"In {context}, {question[0].lower() + question[1:]}", reason, result, summary, blocked=blocked)
