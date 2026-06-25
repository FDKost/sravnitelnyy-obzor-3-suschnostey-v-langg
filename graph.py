import os
import json
from langgraph import StateGraph
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilyClient
from compare_state import CompareState

def plan_criteria(state: CompareState) -> CompareState:
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    prompt = (
        f"Generate a concise list of comparison criteria for the following entities: "
        f"{', '.join(state['entities'])}. "
        f"Return a JSON array of strings."
    )
    response = llm.invoke(prompt).content
    try:
        criteria = json.loads(response)
    except Exception:
        criteria = ["performance", "cost", "ease of use"]
    state["criteria"] = criteria
    return state

def research_entity(state: CompareState) -> CompareState:
    entity = state["entities"][state["entity_index"]]
    criterion = state["criteria"][state["criterion_index"]]
    query = f"{entity} {criterion}"
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    try:
        results = client.search(query=query, max_results=3)
        notes = "\n".join([f"- {r['title']}: {r['snippet']}" for r in results])
    except Exception as e:
        notes = f"Error retrieving data: {e}"
    state["findings"].append({"entity": entity, "criterion": criterion, "notes": notes})
    state["criterion_index"] += 1
    if state["criterion_index"] >= len(state["criteria"]):
        state["criterion_index"] = 0
        state["entity_index"] += 1
    state["continue_"] = state["entity_index"] < len(state["entities"])
    return state

def build_table(state: CompareState) -> CompareState:
    header = "| Entity | Criterion | Notes |\n|---|---|---|"
    rows = []
    for f in state["findings"]:
        rows.append(f"| {f['entity']} | {f['criterion']} | {f['notes']} |")
    table = header + "\n" + "\n".join(rows)
    state["final_table"] = table
    return state

def verdict(state: CompareState) -> CompareState:
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    prompt = (
        f"Based on the following comparison table:\n{state['final_table']}\n"
        f"Provide a concise recommendation of the best entity."
    )
    response = llm.invoke(prompt).content
    state["verdict"] = response.strip()
    return state

graph = StateGraph(CompareState)
graph.add_node("plan_criteria", plan_criteria)
graph.add_node("research_entity", research_entity)
graph.add_node("build_table", build_table)
graph.add_node("verdict", verdict)

graph.set_entry_point("plan_criteria")
graph.add_edge("plan_criteria", "research_entity")
graph.add_conditional_edges(
    "research_entity",
    lambda state: state["continue_"],
    {True: "research_entity", False: "build_table"}
)
graph.add_edge("build_table", "verdict")
graph.set_finish_node("verdict")
