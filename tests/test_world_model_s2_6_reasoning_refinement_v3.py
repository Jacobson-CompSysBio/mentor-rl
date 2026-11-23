"""A known absent gene must not be described as established membership."""
from copy import deepcopy
import json

from scripts.refine_world_model_s2_6_reasoning_v3 import BASE, OLD, NEW, refine_row
from scripts.build_world_model_s2_reasoning_v3 import without_thinking


def test_known_absence_is_a_known_classification_not_membership():
    with (BASE / 'rows.jsonl').open() as stream:
        row = next(row for line in stream if (row := json.loads(line))['metadata']['catalog_case_id'] == 'S2.6.22')
    original = deepcopy(row)
    observations = json.loads(row['messages'][1]['content'])['observations']
    absent = {gene for observation in observations
              if observation['operation'] == 'check_multiplex_membership'
              for gene in observation['result']['absent_gene_ids']}
    assert absent and all(gene in row['messages'][3]['thinking'] for gene in absent)
    assert absent.issubset(row['messages'][-1]['content']['result']['missing_gene_ids'])
    revised, replacements = refine_row(row)
    assert replacements == 1
    assert NEW in revised['messages'][3]['thinking']
    assert OLD not in revised['messages'][3]['thinking']
    assert all(gene in revised['messages'][3]['thinking'] for gene in absent)
    assert without_thinking(revised) == without_thinking(row)
    assert revised['messages'][-1] == row['messages'][-1]
    assert row == original
