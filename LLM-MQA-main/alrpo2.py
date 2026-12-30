"""ALRPO routing, strict probability screening, and dynamic MDT reasoning."""

import json
import math
import re

from api_utils import client
from utils import cleansing_final_output, fully_decode

LETTERS = ("A", "B", "C", "D", "E")


def _answer_letter(text):
    if not text:
        return ""
    match = re.search(r"\b(?:OPTION\s*:\s*)?([A-E])\b", text.upper())
    if match:
        return match.group(1)
    answer, _ = cleansing_final_output(text)
    return answer if answer in LETTERS else ""


def screen_question(handler, question, options, examples,
                    confidence_threshold=0.85):
    """One-pass paper-style screen using the generated token logprob."""
    if len(examples) != 3:
        raise ValueError("ALRPO screening requires exactly three examples.")
    labels = set(options.keys()) if isinstance(options, dict) else set()
    if not labels or not labels.issubset(LETTERS):
        raise ValueError("Options must be a dictionary keyed by A-E.")

    messages = [{
        "role": "system",
        "content": "Answer each medical question with one uppercase option letter only.",
    }]
    for example in examples:
        messages.append({
            "role": "user",
            "content": f"Question: {example['question']}\nOptions: {example['options']}",
        })
        messages.append({
            "role": "assistant",
            "content": str(example["answer"]).strip().upper(),
        })
    messages.append({
        "role": "user",
        "content": f"Question: {question}\nOptions: {options}",
    })

    response = client.chat.completions.create(
        model=handler.engine,
        messages=messages,
        temperature=0,
        top_p=1,
        max_tokens=1,
        logprobs=True,
    )
    choice = response.choices[0]
    token_logprobs = getattr(choice.logprobs, "content", None)
    if not token_logprobs or len(token_logprobs) != 1:
        raise RuntimeError("vLLM did not return one generated token with logprob.")

    token_info = token_logprobs[0]
    logprob = token_info.logprob
    if logprob is None or not math.isfinite(logprob):
        raise RuntimeError(f"Invalid generated-token logprob: {logprob}")

    token_text = token_info.token.strip().upper()
    raw_output = choice.message.content or ""
    answer = token_text if token_text in labels else ""
    probability = math.exp(logprob) if answer else None
    return {
        "answer": answer,
        "confidence": probability,
        "early_exit": bool(answer) and probability >= confidence_threshold,
        "raw_answers": [raw_output],
        "token": token_info.token,
        "logprob": logprob,
        "confidence_threshold": confidence_threshold,
        "confidence_source": "generated_token_logprob",
    }


def build_route_prompt(question, options):
    return f"""You are routing a medical exam question to an appropriate reasoning path.
Internally simulate a clinical physician, a pharmacology expert, and a medical
textbook expert. Assess the reasoning complexity from all three perspectives.

Question: {question}
Options: {options}

Output exactly one line:
Complexity: Intermediate
or:
Complexity: Advanced"""


def route_question(handler, question, options):
    raw = handler.get_output_multiagent(
        system_role="You are a medical reasoning complexity router.",
        user_input=build_route_prompt(question, options),
        temperature=0,
        max_tokens=80,
    )
    raw_lower = (raw or "").lower()
    if "advanced" in raw_lower:
        return "Advanced", raw
    if "intermediate" in raw_lower:
        return "Intermediate", raw
    raise RuntimeError(f"Invalid route output: {raw}")


def _call(handler, system_role, prompt, max_tokens=1000, temperature=0):
    return handler.get_output_multiagent(
        system_role=system_role,
        user_input=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _parse_team_plan(raw_text, max_dynamic_teams, default_experts):
    try:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if match is None:
            raise ValueError("No JSON team plan found")
        plan = json.loads(match.group(0))
        teams = []
        for item in plan.get("teams", [])[:max_dynamic_teams]:
            specialty = str(item.get("specialty", "General Medicine")).strip()
            count = int(item.get("experts", default_experts))
            teams.append({
                "specialty": specialty or "General Medicine",
                "experts": max(1, min(count, 5)),
            })
        if teams:
            return {"teams": teams, "fallback": False}
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    return {
        "teams": [{"specialty": "General Medicine", "experts": default_experts}],
        "fallback": True,
    }


def run_advanced_mdt(handler, question, options,
                     team_count=4, experts_per_team=3):
    """Run IAT, dynamic specialty teams, team summaries, and FRDT."""
    initial = _call(
        handler,
        "You are the Initial Assessment Team in a medical MDT.",
        f"""Question: {question}
Options: {options}

Analyze the case globally. Identify key findings, mechanisms, possible
diagnoses, and the specialties needed for further analysis.""",
        max_tokens=800,
    )

    max_dynamic_teams = max(1, team_count - 2)
    recruitment_raw = _call(
        handler,
        "You dynamically recruit medical specialty teams.",
        f"""Question: {question}
Options: {options}
Initial Assessment Team report:
{initial}

Create specialty teams based on this initial assessment. Do not include IAT or
FRDT. Choose the number of virtual experts for each specialty according to its
complexity. Return JSON only:
{{"teams": [{{"specialty": "Virology", "experts": 3}}]}}

Create between 1 and {max_dynamic_teams} teams. Each team must have 1 to 5
experts. Do not add text outside the JSON.""",
        max_tokens=500,
    )
    recruitment = _parse_team_plan(
        recruitment_raw, max_dynamic_teams, experts_per_team
    )

    team_reports = []
    for team in recruitment["teams"]:
        specialty = team["specialty"]
        expert_reports = []
        for expert_id in range(team["experts"]):
            report = _call(
                handler,
                f"You are Expert {expert_id + 1} in the {specialty} team.",
                f"""Question: {question}
Options: {options}
Initial Assessment Team report:
{initial}

Analyze every option from the perspective of {specialty}. Give supporting and
refuting evidence, then state your preferred option. Do not invent facts.""",
                max_tokens=1000,
            )
            expert_reports.append({"expert_id": expert_id + 1, "report": report})

        expert_text = "\n\n".join(
            f"Expert {item['expert_id']}:\n{item['report']}"
            for item in expert_reports
        )
        team_summary = _call(
            handler,
            f"You coordinate the {specialty} specialty team.",
            f"""Question: {question}
Options: {options}
Reports from {specialty} experts:
{expert_text}

Merge the reports, resolve disagreements, and state the team's conclusion.""",
            max_tokens=1200,
        )
        team_reports.append({
            "specialty": specialty,
            "expert_count": team["experts"],
            "expert_reports": expert_reports,
            "team_summary": team_summary,
        })

    team_text = "\n\n".join(
        f"Specialty: {team['specialty']}\n"
        f"Experts: {team['expert_count']}\n"
        f"Team summary:\n{team['team_summary']}"
        for team in team_reports
    )
    final_report = _call(
        handler,
        "You are the Final Review and Decision Team in a medical MDT.",
        f"""Question: {question}
Options: {options}
Initial Assessment Team report:
{initial}

Dynamically recruited specialty-team reports:
{team_text}

Resolve conflicts, compare all options, and produce the final medical report.
Do not invent patient facts.""",
        max_tokens=1800,
    )
    formatted = _call(
        handler,
        "You are a strict answer-formatting module.",
        f"Final MDT report:\n{final_report}\n\n"
        "Output only Option: A, Option: B, Option: C, Option: D, or Option: E.",
        max_tokens=20,
    )
    return {
        "answer": _answer_letter(formatted),
        "route": "Advanced",
        "initial_assessment": initial,
        "recruitment": recruitment,
        "recruitment_raw": recruitment_raw,
        "team_reports": team_reports,
        "final_report": final_report,
        "formatted_output": formatted,
    }


def alrpo_decode(qid, realqid, question, options, gold_answer, handler,
                 args, dataobj, few_shot_examples):
    screen = screen_question(
        handler, question, options, few_shot_examples,
        confidence_threshold=getattr(args, "confidence_threshold", 0.85),
    )
    if screen["early_exit"]:
        return {
            "question": question, "options": options,
            "pred_answer": screen["answer"], "gold_answer": gold_answer,
            "route": "Screen", "screen": screen,
            "raw_output": screen["raw_answers"][-1],
        }, False, False

    route, route_raw = route_question(handler, question, options)
    if route == "Intermediate":
        original_method = args.method
        args.method = "syn_verif"
        try:
            result, fail_clean, fail_try = fully_decode(
                qid, realqid, question, options, gold_answer,
                handler, args, dataobj,
            )
        finally:
            args.method = original_method
        result["route"] = "Intermediate"
        result["screen"] = screen
        result["route_raw"] = route_raw
        return result, fail_clean, fail_try

    advanced = run_advanced_mdt(
        handler, question, options,
        team_count=getattr(args, "mdt_team_count", 4),
        experts_per_team=getattr(args, "mdt_experts_per_team", 3),
    )
    return {
        "question": question, "options": options,
        "pred_answer": advanced["answer"], "gold_answer": gold_answer,
        "route": "Advanced", "screen": screen, "route_raw": route_raw,
        "mdt": advanced, "raw_output": advanced["formatted_output"],
    }, False, False
