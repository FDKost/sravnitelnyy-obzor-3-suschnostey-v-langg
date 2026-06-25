from typing import TypedDict, List, Dict

class CompareState(TypedDict):
    entities: List[str]
    criteria: List[str]
    findings: List[Dict[str, str]]
    final_table: str
    verdict: str
    entity_index: int
    criterion_index: int
    continue_: bool
