"""Validate native S3 traces for the shared trainer and structured evaluator."""

import hashlib

from .sampling import CASES
from .traces import ROW_SCHEMA
from ..s2_production_adapter import _wire, family_route_identities, tools_sha256


def validate_row(row, *, expected_split, contract_routes):
    metadata = _wire(row)
    family, case = metadata.get("question_family"), metadata.get("catalog_case_id")
    if (case not in CASES or family != case.rsplit(".", 1)[0]
            or metadata.get("split") != expected_split or metadata.get("schema_version") != ROW_SCHEMA
            or metadata.get("supervision") != "current_turn_assistant_only"
            or "source_stage" in metadata):
        raise ValueError("S3 trace differs from its case or split contract")
    prompt_hash = hashlib.sha256(row["messages"][0]["content"].encode()).hexdigest()
    identity = metadata.get("tool_contract_version"), prompt_hash, tools_sha256(row["tools"])
    if (prompt_hash != metadata.get("system_prompt_sha256")
            or identity not in family_route_identities(contract_routes, family)):
        raise ValueError("S3 trace differs from its pinned prompt and tools")
    return metadata
