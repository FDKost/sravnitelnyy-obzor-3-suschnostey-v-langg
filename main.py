import argparse
import os
from dotenv import load_dotenv
from graph import graph
from compare_state import CompareState

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Compare three entities using LangGraph and Tavily.")
    parser.add_argument("entities", nargs="*", help="Three entities to compare (e.g., Chroma FAISS Qdrant)")
    args = parser.parse_args()
    if not args.entities:
        entities = ["Chroma", "FAISS", "Qdrant"]
    elif len(args.entities) == 3:
        entities = args.entities
    else:
        print("Please provide exactly three entities or none.")
        return
    initial_state: CompareState = {
        "entities": entities,
        "criteria": [],
        "findings": [],
        "entity_index": 0,
        "criterion_index": 0,
        "continue_": True,
        "final_table": "",
        "verdict": ""
    }
    compiled = graph.compile()
    final_state = compiled(initial_state)
    print("\n=== Plan Criteria ===")
    print(", ".join(final_state["criteria"]))
    print("\n=== Findings ===")
    for f in final_state["findings"]:
        print(f"- Entity: {f['entity']}, Criterion: {f['criterion']}")
        print(f"  Notes:\n{f['notes']}")
    print("\n=== Final Table ===")
    print(final_state["final_table"])
    print("\n=== Verdict ===")
    print(final_state["verdict"])

if __name__ == "__main__":
    main()
