"""S2 v4 worked derivations, and v3's list and assignment notation turned into prose.

The v3 final blocks stated their derived values ("Using strong connectivity gives
components [[A], [B, C]], so component_count=2"); the types whose answers depend
on such values failed most (850 test rows). Here the derivations the model got
wrong are worked step by step, from the same values v3 printed:

* a degree percentile, by long division to the seventh decimal and half-up
  rounding to six (S2.8.21 missed the third decimal in all 64 test rows);
* a component partition, by joining edges for weak or undirected connectivity
  and by mutual reachability for strong connectivity (S2.10.14, S2.10.25);
* a shared-neighbor intersection, by naming which members appear in both;
* the claim cards an answer needs, one per claim the request names
  (S2.11.6 and S2.13.30 returned one card where two or three were asked).

Every worked result is checked against the value v3 printed, so a derivation
can only restate the answer, never change it. Afterwards, bracketed lists
become English lists and "field=value" becomes "field is value"; a list
longer than LONG_LIST shows its first few members and its size.
"""
import re

from .s2_components import components
from .s2_wording_v4 import listed

LONG_LIST = 20

PERCENTILE = re.compile(r'The percentile is 100\*\(2\*(\d+)\+(\d+)-1\)/\(2\*\((\d+)-1\)\)=(\d+)/(\d+), displayed as ([\d.]+)\.')
COMPONENTS = re.compile(r'The retained native edge pairs are (\[.*?\]|\[\])\. Using (\w+) connectivity gives components (\[.*?\]), '
                        r'so component_count=(\d+)\.')
INTERSECT = re.compile(r'Intersect \[([^\]]*)\] with \[([^\]]*)\]: \[([^\]]*)\]\.')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _ids(text):
    return [item.strip() for item in text.split(',') if item.strip()]


def long_division(numerator, denominator, places=6):
    """numerator / denominator worked digit by digit, rounded half-up to `places` decimals."""
    whole, remainder = divmod(numerator, denominator)
    steps, digits = [], []
    for _ in range(places + 1):
        dividend = remainder * 10
        digit, remainder = divmod(dividend, denominator)
        digits.append(digit)
        steps.append(f'{dividend} gives {digit} (remainder {remainder})')
    scaled = whole * 10 ** places + int(''.join(map(str, digits[:places])))
    if digits[places] >= 5:
        scaled += 1
    value = f'{scaled // 10 ** places}.{scaled % 10 ** places:0{places}d}'
    raw = f"{whole}.{''.join(map(str, digits))}"
    work = (f'{numerator} divided by {denominator} is {whole} with remainder {numerator - whole * denominator}; '
            f'bringing down zeros, {"; ".join(steps)}. That gives {raw}..., which rounds half-up to {value}')
    return work, value


def percentile(match):
    lower, equal, size, numerator, denominator, shown = match.groups()
    lower, equal, size, numerator, denominator = map(int, (lower, equal, size, numerator, denominator))
    require(numerator == 100 * (2 * lower + equal - 1) and denominator == 2 * (size - 1), 'percentile operands changed')
    work, value = long_division(numerator, denominator)
    require(float(value) == float(shown), f'long division {value} disagrees with the displayed {shown}')
    return (f'The percentile is 100 × (2 × {lower} + {equal} − 1) / (2 × ({size} − 1)) = {numerator} / {denominator}. '
            f'{work}, so the percentile is {value}.')


def _nested(text):
    """'[[A, B], [C]]' -> [['A', 'B'], ['C']]."""
    return [_ids(group) for group in re.findall(r'\[([^\[\]]*)\]', text[1:-1])] if text != '[]' else []


def worked_components(members, edges, kind, requested=()):
    """How members fall into components: edge by edge for weak or undirected, by mutual reachability for strong."""
    groups = components(members, edges, kind)
    if not members:
        return groups, (f'None of {listed(requested)} is a selected member, so there are no components.' if requested
                        else 'The input list is empty, so there are no components.')
    if not edges:
        return groups, (f'No retained edge links any of {listed(members)}, so each is its own component and '
                        f'component_count is {len(groups)}.')
    if kind == 'strong':
        reach = {gene: {gene} for gene in members}
        changed = True
        while changed:
            changed = False
            for a, b in edges:
                if a in reach and b in reach:
                    for gene in members:
                        if a in reach[gene] and b not in reach[gene]:
                            reach[gene].add(b)
                            changed = True
        lines = []
        for gene in members:
            others = sorted(reach[gene] - {gene})
            lines.append(f'{gene} reaches {listed(others)}' if others else f'{gene} reaches no other member')
        text = ('Following edge direction, ' + '; '.join(lines) + ', and members that reach each other share a strong component')
    else:
        joined, notes = {gene: {gene} for gene in members}, []
        for a, b in edges:
            if a not in joined or b not in joined:
                continue
            if joined[a] is joined[b]:
                notes.append(f'{a}–{b} is already inside one group')
            else:
                merged = joined[a] | joined[b]
                for gene in merged:
                    joined[gene] = merged
                notes.append(f'{a}–{b} joins {listed(sorted(merged))}')
        text = ('Starting with each member alone, ' + '; '.join(notes) if notes
                else 'No retained edge joins two members, so each member stays alone')
    rendered = '; '.join(listed(group) for group in groups)
    return groups, f'{text}. The components are {rendered}, so component_count is {len(groups)}.'


def components_sentence(match, plan, index):
    edges_text, kind, groups_text, count = match.groups()
    turn = plan['turns'][index]
    arithmetic = turn.get('projection_proof') or turn
    node = next(n for n in arithmetic['derivations'] if n['operation'] == 'component_partition')
    members, edges = [i['value'] for i in node['inputs']]
    groups, text = worked_components(members, edges, kind, plan['task']['request'].get('gene_ids') or ())
    require(groups == _nested(groups_text) and len(groups) == int(count), 'worked components disagree with v3')
    if not edges or not members:
        return text
    pairs = '; '.join(f'{a} → {b}' if kind in ('strong', 'weak') else f'{a}–{b}' for a, b in edges)
    return f'The retained edges are {pairs}. ' + text


def intersection_sentence(match):
    first, second, shared = (_ids(group) for group in match.groups())
    require(sorted(set(first) & set(second)) == sorted(shared), 'intersection changed')
    if not first or not second:
        present = first or second
        return (f'Only one set has members ({listed(present)}), so the shared set is empty.' if present
                else 'Both sets are empty, so the shared set is empty.')
    both = [gene for gene in first if gene in set(second)]
    if not both:
        return f'None of {listed(first)} appears among {listed(second)}, so the shared set is empty.'
    return f'Of {listed(first)}, the members also among {listed(second)} are {listed(both)}, so the shared set is {listed(shared)}.'


def claim_enumeration(answer, options=None):
    """The cards an answer needs: one per claim the request names (S2.13), or, for a path
    card (S2.11), the pair card plus a one-gene card for each affected input when those are asked for."""
    options = options or {}
    result = answer.get('result') if isinstance(answer.get('result'), dict) else {}
    cards = result.get('claim_cards') or []
    claims = [card.get('claim') for card in cards if card.get('claim')]
    if len(claims) >= 2:
        return f'The request names {len(claims)} claims, {listed(claims)}, so the answer carries {len(claims)} cards, one for each.'
    if not cards or options.get('membership_cards') is None or claims:
        return None
    pair = next((c['subject']['gene_ids'] for c in cards if len(c.get('subject', {}).get('gene_ids', [])) == 2), None)
    singles = [c['subject']['gene_ids'][0] for c in cards if len(c.get('subject', {}).get('gene_ids', [])) == 1]
    if pair is None:
        return None
    base = f'the pair card for {pair[0]} and {pair[1]}'
    if not options['membership_cards']:
        require(not singles, 'one-gene cards without a request for them')
        return f'One-gene membership cards are not requested, so {base} is the only card.'
    if not singles:
        return f'Affected one-gene membership cards are requested, but no input is affected, so {base} is the only card.'
    verb = 'is' if len(singles) == 1 else 'are'
    return (f'Affected one-gene membership cards are requested and {listed(singles)} {verb} affected, '
            f'so the answer carries {len(cards)} cards: {base} plus one for {listed(singles)}.')


def _render_list(items):
    if not items:
        return 'none'
    if len(items) > LONG_LIST:
        return f'{", ".join(items[:3])} and {len(items) - 3} more ({len(items)} in all)'
    return listed(items)


def prose_lists(text):
    """Bracketed lists as English: '[A, B, C]' -> 'A, B and C'; '[[A, B], [C]]' -> 'A and B; C'; '[]' -> 'none'."""
    def nested(match):
        groups = _nested(match.group(0))
        return '; '.join(_render_list(group) for group in groups) if groups else 'none'
    text = re.sub(r'\[\[[^\[\]]*\](?:, \[[^\[\]]*\])*\]', nested, text)
    return re.sub(r'\[([^\[\]]*)\]', lambda m: _render_list(_ids(m.group(1))), text)


def prose_assignments(text):
    """'gives layer_gene_count=3' -> 'gives a layer_gene_count of 3'; 'edge_exists=true' -> 'edge_exists is true'.
    Lowercase field names only, so L=0 and arithmetic stay as they are."""
    text = re.sub(r'\b(gives|giving|give) ([a-z][a-z_]*[a-z])=(-?\d+(?:\.\d+)?)\b', r'\1 a \2 of \3', text)
    return re.sub(r'\b([a-z][a-z_]*[a-z])=(true|false|null|-?\d+(?:\.\d+)?)\b', r'\1 is \2', text)


def derive(text, plan, index):
    """Work the failing derivations in a block, then put its notation into prose."""
    text = PERCENTILE.sub(percentile, text)
    text = COMPONENTS.sub(lambda m: components_sentence(m, plan, index), text)
    text = INTERSECT.sub(intersection_sentence, text)
    return prose_assignments(prose_lists(text))
