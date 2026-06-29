import os
import json
import anthropic
from aria.agent.tools import risk_score, causal_drivers, intervention_rank
from aria.agent.prompts import SYSTEM_PROMPT, TOOL_DEFINITIONS
import pandas as pd


def run_aria_agent(employee_id: int, df: pd.DataFrame, verbose: bool = True) -> dict:
    """Run ARIA agentic loop for a given employee.

    Parameters
    ----------
    employee_id : int
        The employee's EmployeeNumber.
    df : pd.DataFrame
        Full dataset with raw feature columns.
    verbose : bool
        If True, prints tool calls and responses.

    Returns
    -------
    dict with employee_id, final_memo (str), and trace (list).
    """
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    tool_map = {
        "risk_score": lambda inp: risk_score(inp["employee_id"], df),
        "causal_drivers": lambda inp: causal_drivers(inp["employee_id"], df),
        "intervention_rank": lambda inp: intervention_rank(inp["employee_id"], df),
    }

    messages = [{"role": "user", "content": f"Please assess employee #{employee_id} and produce a retention memo."}]
    trace = []

    for _ in range(6):  # max 6 turns
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
            messages=messages,
        )

        if verbose:
            print(f"[ARIA] Stop reason: {response.stop_reason}")

        if response.stop_reason == "end_turn":
            final_text = next((b.text for b in response.content if hasattr(b, "text")), "")
            trace.append({"role": "assistant", "content": final_text})
            return {"employee_id": employee_id, "final_memo": final_text, "trace": trace}

        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                fn = tool_map.get(block.name)
                result = fn(block.input) if fn else {"error": f"Unknown tool: {block.name}"}
                if verbose:
                    print(f"[TOOL] {block.name}({block.input}) -> {json.dumps(result, indent=2)}")
                trace.append({"tool": block.name, "input": block.input, "output": result})
                tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(result)})

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})

    return {"employee_id": employee_id, "final_memo": "Max turns reached.", "trace": trace}
