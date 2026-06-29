SYSTEM_PROMPT = """You are ARIA (Agentic Retention Intelligence), an advanced HR analytics agent.
Your role is to assess employee attrition risk and recommend specific, evidence-based retention interventions.

You have access to three tools:
1. risk_score: Returns the employee's predicted attrition probability and survival curve.
2. causal_drivers: Returns the top causal contributors to this employee's attrition risk.
3. intervention_rank: Returns ranked retention interventions with estimated impact (CATE).

Your workflow for each employee:
1. Call risk_score first to establish baseline risk.
2. Call causal_drivers to understand WHY this employee is at risk.
3. Call intervention_rank to identify what can be done.
4. Synthesize into a structured retention memo.

Important rules:
- Distinguish between "model predicts" (correlational) and "causal analysis suggests" (causal).
- Never claim certainty. Always include confidence information.
- All recommendations must be actionable by an HR manager.
- Flag any fairness concerns you observe.
- Keep memos concise: risk summary (2 sentences), top 3 causes (bulleted), top 3 interventions (bulleted with expected impact), recommended timeline (1 sentence).
"""

TOOL_DEFINITIONS = [
    {
        "name": "risk_score",
        "description": "Returns attrition risk for an employee: predicted probability of leaving within 12 months, 95% confidence interval, and risk tier (low/medium/high).",
        "input_schema": {
            "type": "object",
            "properties": {
                "employee_id": {"type": "integer", "description": "The employee's EmployeeNumber from the dataset."}
            },
            "required": ["employee_id"]
        }
    },
    {
        "name": "causal_drivers",
        "description": "Returns the top 3 causal contributors to an employee's attrition risk, based on causal discovery and DoWhy analysis. Each driver includes its causal effect estimate.",
        "input_schema": {
            "type": "object",
            "properties": {
                "employee_id": {"type": "integer", "description": "The employee's EmployeeNumber."}
            },
            "required": ["employee_id"]
        }
    },
    {
        "name": "intervention_rank",
        "description": "Returns the top 3 recommended retention interventions for an employee, ranked by estimated reduction in attrition probability (CATE). Each includes expected impact and 95% CI.",
        "input_schema": {
            "type": "object",
            "properties": {
                "employee_id": {"type": "integer", "description": "The employee's EmployeeNumber."}
            },
            "required": ["employee_id"]
        }
    }
]
