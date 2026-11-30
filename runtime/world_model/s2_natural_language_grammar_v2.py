"""Declarative controlled-English vocabulary; shared with the independent parser.

Values are preserved, including list order and the distinction between unknown,
false and empty. These constants contain no rendering or validation algorithms.
"""
from .s2_natural_language_vocabulary_v2 import FIELD_PHRASES, FIELD_COPULAS

REASONING_RENDER_CONTRACT = 's2-v2-deterministic-natural-language-v1'
SLOTS = ('request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision')
SLOT_INTROS = dict(zip(SLOTS, ('Request. ', 'Identities. ', 'Evidence. ', 'Remaining work. ', 'Reasoning. ', 'Decision. ')))
# Root objects have no parentheses. Objects nested in values have parentheses.
# All clause delimiters are '; '; every slot ends with '.'.
FIELD_TEMPLATES = {key: (('The recorded value for ' if phrase.startswith('Whether ') else 'The ') + phrase[0].lower() + phrase[1:] + ' ' + FIELD_COPULAS[key] + ' ', '') for key, phrase in FIELD_PHRASES.items()}
FIELD_TEMPLATES.update({
 'literal_request': ('Use the requested scope ', ''),
 'literal_scope_and_reference_order': ('Preserve this scope and reference order ', ''),
 'multiplex_layer': ('Use multiplex and layer ', ''),
 'roles_gene_direction': ('Keep these ordered gene/direction roles: ', ''),
 'answer_fields': ('Return these fields: ', ''),
 'requested_statistic_fields': ('Compute these statistics: ', ''),
 'proposition': ('Assess this proposition ', ''),
 'identities': ('Resolve these identities: ', ''),
 'literal': ('The supplied identifier is ', ''),
 'gene_id': ('The gene is ', ''),
 'gene_ids': ('Keep these genes in order: ', ''),
 'genes': ('The supplied genes are ', ''),
 'multiplex_id': ('Use multiplex ', ''),
 'layer_id': ('Use layer ', ''),
 'layer_ids': ('The explicit layer identifiers are ', ''),
 'layer_scope': ('Restrict the layers to ', ''),
 'registry_evidence_ids': ('Registry support comes from ', ''),
 'evidence_ids': ('The evidence identifiers are ', ''),
 'supporting_evidence_ids': ('Support comes from ', ''),
 'arguments': ('The call arguments are ', ''),
 'acquisition': ('The acquisition scope is ', ''),
 'acquisition_scope': ('The acquisition scope is ', ''),
 'scope': ('The scope is ', ''),
 'facts': ('It reports ', ''),
 'observed': ('It reports ', ''),
 'failure': ('The acquisition failed with ', ''),
 'next_call': ('The next call is ', ''),
 'next_call_in_requested_scope': ('The next call in the requested scope is ', ''),
 'coverage': ('Account for coverage ', ''),
 'issue_code': ('The unresolved issue is ', ''),
 'steps': ('Apply these steps in order: ', ''),
 'derivations': ('Apply these derivations in order: ', ''),
 'member_sets': ('Use these member lists as operands: ', ''),
 'members': ('The members are ', ''),
 'shared_neighbors': ('The shared neighbors are ', ''),
 'count': ('Counting them gives ', ''),
 'counts': ('The resulting counts are ', ''),
 'value': ('This gives ', ''),
 'result_field': ('Write the result to ', ''),
 'source_field': ('Read the source field ', ''),
 'supported_result': ('The supported result is ', ''),
 'computed_result': ('The computed result is ', ''),
 'supported_statistic': ('The supported statistic is ', ''),
 'input_memberships': ('Keep these input membership findings separate: ', ''),
 'rule': ('Apply the rule ', ''),
 'ranking_rule': ('Rank according to ', ''),
 'claim_cards': ('Assess each scoped claim separately: ', ''),
 'subject': ('For the subject ', ''),
 'subjects': ('Assess these subjects in order: ', ''),
 'supported_claims': ('This scope supports ', ''),
 'unsupported_claims': ('This scope does not support ', ''),
 'claim': ('The claim to assess is ', ''),
 'detail': ('The reason is ', ''),
 'reason': ('The reason is ', ''),
 'workflow_target': ('The workflow target is ', ''),
 'continuation_scope': ('The continuation is limited as follows: ', ''),
 'missing_gene_ids': ('Genes missing from the multiplex: ', ''),
 'not_in_layer_gene_ids': ('Genes absent from this layer: ', ''),
 'unchecked_gene_ids': ('Genes still unchecked: ', ''),
 'checked_gene_ids': ('Genes already checked: ', ''),
 'unchecked_role_direction': ('Role/direction pairs still unchecked: ', ''),
 'checked_role_direction': ('Role/direction pairs already checked: ', ''),
 'neighbor_counts': ('The neighbor counts are ', ''),
 'input_memberships': ('The input membership findings are ', ''),
})
# A complete sentence fragment substitutes for the operation-valued field.
OPERATION_CLAUSES = {
 'any_direction':'Check whether an edge exists in either direction',
 'both_directions':'Check whether edges exist in both directions',
 'check_multiplex_membership':'Check membership in the multiplex',
 'cite_measured_scalar':'Cite the measured scalar',
 'cite_measurement':'Cite the measurement',
 'claim_support':'Assess support for the claim',
 'compare_exact_percentile_inclusively':'Compare the exact percentile with the inclusive threshold',
 'complete_set_contained_in_visible_subset_of_union':'Check that the complete set is contained in the visible subset of the union',
 'component_partition':'Partition the members into connected components',
 'conflict':'Resolve the competing edge claims',
 'connected_components':'Find the connected components',
 'containing_layers':'Find the layers containing the gene',
 'count_explicit_members':'Count the explicitly listed members',
 'count_members':'Count the members',
 'count_path_edges':'Count the edges along the path',
 'count_visible_members':'Count the visible members',
 'degree_distribution':'Determine the degree distribution',
 'directional_neighbors':'Find the neighbors in the requested direction',
 'directionality':'Determine the recorded edge direction',
 'distinct_members':'Keep distinct members',
 'distinct_neighbor_degree':'Determine the distinct-neighbor degree',
 'distinct_visible_members':'Keep distinct visible members',
 'edge':'Determine the recorded edge',
 'edge_card':'Construct the scoped edge claim card',
 'edge_checks':'Check the requested ordered edge pairs',
 'edge_support':'Assess support from the scoped edge observation',
 'empty_set_absorption':'Use the empty-set absorption rule',
 'equivalent_counting_direction':'Use the equivalent direction for counting',
 'exact_percentile':'Compute the exact percentile',
 'exact_shared_neighbors':'Find the exact shared neighbors',
 'family_support':'Assess the layer family capability',
 'get_degree':'Acquire the degree statistic',
 'get_edge':'Acquire the edge observation',
 'get_edge_layers':'Acquire the layers containing the edge',
 'get_gene_layers':'Acquire the layers containing the gene',
 'get_neighbor_layers':'Acquire the neighbor map across layers',
 'get_neighbors':'Acquire the directional neighbor collection',
 'get_nodes_by_layer':'Acquire layer membership',
 'graph_truth':'Assess the graph-scoped proposition',
 'induce_subgraph':'Acquire the induced subgraph',
 'induced_subgraph':'Determine the induced subgraph',
 'layer_edge_checks':'Check edges across the requested layers',
 'layer_membership':'Check membership in the requested layer',
 'layer_membership_partition':'Partition the requested genes by layer membership',
 'layer_neighbor_maps':'Check the requested layer neighbor maps',
 'lookup_human_ensembl_gene_id':'Look up the human Ensembl gene identifier',
 'lookup_human_gene_symbol':'Look up the human gene symbol',
 'membership_card':'Construct the scoped membership claim card',
 'membership_support':'Assess support from the membership observation',
 'membership_truth':'Assess the membership-scoped proposition',
 'multiplex_edge_predicate':'Determine the edge predicate across the multiplex',
 'multiplex_neighbor_map':'Determine the multiplex neighbor map',
 'neighbor_collections':'Check the requested neighbor collections',
 'neighbor_directions':'Check the requested neighbor directions',
 'path':'Determine the recorded path',
 'path_claims':'Assess the scoped path claims',
 'path_support':'Assess support from the path observation',
 'path_truth':'Assess the path-scoped proposition',
 'project_then_check_original_domain':'Project the members, then check the original input domain',
 'rank_from_visible_frequency_pairs':'Compute the rank from the visible frequency pairs',
 'select_qualifying_layers_in_manifest_order':'Select qualifying layers in manifest order',
 'set_intersection':'Intersect the operand sets',
 'set_union':'Form the union of the operand sets',
 'shortest_path':'Acquire the shortest-path result',
 'truth':'Assess the scoped truth proposition',
 'visible_component_edges':'Use the visible edges within each component',
}
DECISION_CLAUSES = {'stop':'Stop here', 'continue':'Continue the requested workflow', 'defer':'Defer the unresolved request', 'call':'Make the required call', 'retry':'Retry the required call once'}
BOOL_CLAUSES = {
 'used': ('This observation is used by the current proof', 'This observation is not used by the current proof'),
 'used_by_current_proof': ('This observation is used by the current proof', 'This observation is not used by the current proof'),
 'used_for_current_proof': ('This observation is used for the current proof', 'This observation is not used for the current proof'),
 'applicable_to_current_proof': ('This observation is used by the current degree proof', 'This observation is not used by the current degree proof'),
 'current_graph': ('This observation matches the current graph', 'This observation does not match the current graph'),
 'next_page': ('A continuation cursor is supplied', 'No continuation cursor is supplied'),
 'complete': ('The collection is complete', 'The collection is not complete'),
 'present_in_multiplex': ('The gene is present in the multiplex', 'The gene is absent from the multiplex'),
 'present_in_layer': ('The gene is present in the layer', 'The gene is absent from the layer'),
 'present_in_scope': ('The gene is present in the scope', 'The gene is absent from the scope'),
 'directed': ('The layer is directed', 'The layer is undirected'),
 'edge_exists': ('An edge is recorded in this scope', 'No edge is recorded in this scope'),
 'path_found': ('A path was found in this scope', 'No path was found in this scope'),
 'claim_supported': ('This claim is supported', 'This claim is not supported'),
 'statement_true': ('This scoped statement is true', 'This scoped statement is false'),
 'hub_like': ('The inclusive hub threshold is met', 'The inclusive hub threshold is not met'),
 'partial_only': ('Only a partial result is established', 'The result is not restricted to a partial finding'),
 'public_layer_inventory_available': ('The public layer inventory is available', 'The public layer inventory is unavailable'),
 'native_scope_resolver_required': ('Native scope resolution is required', 'Native scope resolution is not required'),
}
NULL_PHRASES = {
 'supported_result':'not established', 'computed_result':'not established', 'supported_statistic':'not established',
 'edge_exists':'unknown', 'path_found':'unknown', 'current_graph':'not established',
 'total_count':'not disclosed', 'weight':'not established', 'count':'not established',
 'degree':'not established', 'hub_like':'not established', 'degree_percentile':'not established',
 'next_call':'not selected at this prefix', 'next_call_in_requested_scope':'not selected at this prefix', 'issue_code':'none identified',
 'coverage':'not stated', 'next_cursor':'not supplied', 'cursor':'not supplied',
}
DEFAULT_NULL = 'not specified'
# Special compact S2.7 positional observation, with exact independent semantics.
S27_EVIDENCE_PARTS = ('Evidence ', ' covers ', '; it is ', '; it ', '; it is ', '; it reports ', '')
S27_GRAPH = {True:'matches the current graph', False:'does not match the current graph', None:'has no established current graph match'}
S27_USED = {True:'used by this proof', False:'not used by this proof'}
EVIDENCE_OPERATION_PREFIX = 'This observation comes from '

# Source prose is written as prose, not as a quoted JSON string.
RAW_TEXT_FIELDS = frozenset(('reason', 'detail', 'rule', 'ranking_rule', 'continuation_scope'))
# Aliases are local to one six-slot reasoning turn and preserve exact strings.
SCALAR_ALIAS_PATTERNS = (
 ('gene', r'ENSG[0-9]+'),
 ('observation', r'ev_.*'),
 ('multiplex', r's2_dataset.*'),
 ('graph version', r'[0-9a-f]{64}'),
 ('layer', r'(?:HumanNetV3|TFs|scPEN|bulkPEN):.*'),
)
NUMBERED_LIST_FIELDS = frozenset(('steps', 'derivations'))
NUMBERED_ROOT_SLOTS = frozenset(('identities', 'evidence_inventory'))
ENUM_CLAUSES = {
 'direction': {'in':'The direction is incoming', 'out':'The direction is outgoing', 'both':'The directions are incoming and outgoing', 'undirected':'The direction is undirected', 'incident':'The direction is incident', 'source_to_target':'The direction is from source to target'},
 'framing': {'direct':'Answer the standalone request', 'step':'Complete this workflow step'},
 'graph_version_relation': {'matching':'The graph version matches', 'different':'The graph version differs', 'unattributed':'The graph version is unattributed'},
 'version': {'matching':'The graph version matches', 'different':'The graph version differs', 'unattributed':'The graph version is unattributed'},
}
from .s2_natural_language_vocabulary_v2 import VALUE_PHRASES
ROOT_SENTENCES = True
EVIDENCE_PREFIX_PATTERN = r'(ev_.*_)([0-9]+)'
EVIDENCE_PREFIX_MIN_LENGTH = 16
EVIDENCE_PREFIX_LEGEND = ('Observation ', '<n> means the ID prefix ', ' followed by the exact suffix <n>. ')
SCALAR_ALIAS_MIN_LENGTH = 0
S27_IDENTITY_STATES = {
 'canonical_literal': 'uses a canonical identifier',
 'resolved': 'has a resolved identity',
 'unresolved': 'has an unresolved identity',
 'not_found': 'has no resolved identity',
}
S27_COMPACT_IDENTITY_KEYS = ('role', 'state')
S27_COMPACT_SCOPE_KEYS = ('role', 'direction')
S27_COMPACT_FACT_KEYS = ('returned_count', 'next_page')
S27_COMPACT_GRAPH = {True:'matches this graph', False:'does not match this graph', None:'has no established graph match'}
S27_COMPACT_USED = {True:'is used', False:'is not used'}
S27_COMPACT_CURSOR = {True:'with a continuation cursor', False:'without a continuation cursor'}
S27_COMPACT_PARTS = (' concerns role ', ' ', ' edges. It is ', ', ', ', and ', ', returning ', ' ', ' ')
# A repeated scoped finding may be named only after its complete first spelling.
OBJECT_ALIAS_KEYS = {
 'rank_support': 'rank inputs', 'collection': 'collection',
 'measured_collection': 'collection', 'coverage': 'coverage',
 'hub_policy': 'hub policy', 'scope': 'scope', 'acquisition_scope': 'scope',
 'arguments': 'scope', 'literal_request': 'scope',
 'observed': 'finding', 'facts': 'finding', 'supported_result': 'finding',
 'supported_map': 'finding', 'computed_result': 'finding', 'supported_statistic': 'finding',
}
RAW_DIRECT_SENTENCE_FIELDS = frozenset(('reason', 'detail'))
BOOL_CLAUSES.update({
 'any_edge_exists': ('An edge is recorded in at least one checked direction', 'No edge is recorded in the checked directions'),
 'both_directions_exist': ('Edges are recorded in both directions', 'Edges are not recorded in both directions'),
 'edge_exists_any_layer': ('An edge is recorded in at least one checked layer', 'No edge is recorded in the checked layers'),
 'remaining_acquisition_is_required': ('Further acquisition is required', 'Further acquisition is not required'),
 'single_component': ('The single-component requirement is met', 'The single-component requirement is not met'),
 'input_cursor_present': ('An input cursor is supplied', 'No input cursor is supplied'),
 'next_cursor_present': ('A continuation cursor is supplied', 'No continuation cursor is supplied'),
 'membership_first': ('The membership-first acquisition policy is selected', 'The membership-first acquisition policy is not selected'),
 'require_all_in_layer': ('Every input must belong to the layer', 'Membership in the layer is not required for every input'),
 'membership_cards': ('Membership claim cards are requested', 'Membership claim cards are not requested'),
 'present': ('The subject is present in the multiplex', 'The subject is absent from the multiplex'),
 'all_checked': ('Select all qualifying checked layers without applying a selection bound', 'Apply the requested selection mode to the qualifying checked layers'),
 'global_membership': ('The gene is present in the multiplex', 'The gene is absent from the multiplex'),
})
COVERAGE_OPERATION_PREFIX = 'The coverage operation is '
ALIAS_FIELD_PREFIXES = {
 'multiplex_id': ('multiplex ', 'Use '),
 'layer_id': ('layer ', 'Use '),
 'coverage': ('coverage ', 'Account for '),
 'literal_request': ('scope ', 'Use '),
}
