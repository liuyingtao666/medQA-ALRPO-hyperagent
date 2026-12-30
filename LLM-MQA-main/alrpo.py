"""ALRPO routing and advanced MDT path for the existing LLM-MedQA project.

Copy this file into the directory that contains utils.py, prompt_generator.py,
and api_utils.py.  The intermediate path reuses fully_decode from utils.py.
"""

import math
import re

from api_utils import client
from utils import cleansing_final_output, fully_decode


LETTERS = ("A", "B", "C", "D", "E")


def _answer_letter(text):
    """Extract the first valid option letter from a constrained answer."""
    if not text:
        return ""
    match = re.search(r"\b(?:Option\s*:\s*)?([A-E])\b", text.upper())
    return match.group(1) if match else cleansing_final_output(text)[0]


def screen_question(handler, question, options, examples, confidence_threshold=0.85):
    """Score the greedy option token using its reported vocabulary log probability."""
    if len(examples) != 3:
        raise ValueError("ALRPO screening requires three labeled demonstrations.")
    labels = set(options)
    if not labels or not labels.issubset(LETTERS):
        raise ValueError("Expected MedQA options keyed by uppercase option letters.")

    messages = [{"role": "system", "content":
                 "Answer each medical exam question with one uppercase option letter only."}]
    for example in examples:
        messages.extend([
            {"role": "user", "content": f"Question: {example['question']}\nOptions: {example['options']}"},
            {"role": "assistant", "content": example["answer"]},
        ])
    messages.append({"role": "user", "content": f"Question: {question}\nOptions: {options}"})
    choice = client.chat.completions.create(
        model=handler.engine, messages=messages, temperature=0, top_p=1,
        max_tokens=1, logprobs=True,
    ).choices[0]
    tokens = getattr(choice.logprobs, "content", None)
    if not tokens or len(tokens) != 1:
        raise RuntimeError("Screening needs one generated token with vLLM chat logprobs.")
    token = tokens[0]
    lp = token.logprob
    if lp is None or not math.isfinite(lp) or lp > 0 or lp == -9999:
        raise RuntimeError(f"Missing or invalid generated-token logprob: {lp}")
    letter = token.token.strip()
    raw = choice.message.content or ""
    valid = letter in labels and raw.strip() == letter
    probability = math.exp(lp) if valid else None
    return {
        "answer": letter if valid else "",
        "confidence": probability,
        "early_exit": valid and probability >= confidence_threshold,
        "raw_answers": [raw],
        "token": token.token,
        "logprob": lp,
        "confidence_threshold": confidence_threshold,
        "confidence_source": "generated_token_logprob",
    }


def build_route_prompt(question, options):
    return f"""You are routing a medical exam question to an appropriate reasoning path.
Simulate three independent roles before giving one consensus label.
1. Clinical physician: assess clinical complexity and differential diagnosis.
2. Pharmacology expert: assess mechanism, interactions, and knowledge depth.
3. Medical textbook expert: assess whether this is a routine fact or a multi-step case.

Question: {question}
Options: {options}

Output exactly one line, either:
Complexity: Intermediate
or:
Complexity: Advanced
Do not output any other label."""


def route_question(handler, question, options):
    raw = handler.get_output_multiagent(
        system_role="You are a medical reasoning complexity router.",
        user_input=build_route_prompt(question, options),
        temperature=0,
        max_tokens=80,
    )
    label = "Advanced" if re.search(r"advanced", raw or "", re.I) else "Intermediate"
    return label, raw


def _call(handler, system_role, prompt, max_tokens=1000, temperature=0):
    return handler.get_output_multiagent(
        system_role=system_role,
        user_input=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def run_advanced_mdt(handler, question, options, team_count=4, experts_per_team=3):
    """Run the Advanced ALRPO path with IAT, specialty teams, and FRDT."""
    recruitment = _call(
        handler,
        "You recruit medical experts for a multidisciplinary consultation.",
        f"""Question: {question}
Options: {options}
Create {max(1, team_count - 2)} specialty teams. Keep each team focused on a
distinct medical domain. Include the fixed teams Initial Assessment Team and
Final Review and Decision Team. Return a numbered list of specialty names only.""",
        max_tokens=300,
    )

    initial = _call(
        handler,
        "You are the Initial Assessment Team in a medical MDT.",
        f"Question: {question}\nOptions: {options}\nProvide the key findings, differential diagnoses, and reasoning issues that specialty teams must examine.",
        max_tokens=800,
    )

    specialty_prompt = (
        f"Question: {question}\nOptions: {options}\n"
        f"Initial assessment:\n{initial}\n\n"
        f"Recruitment proposal:\n{recruitment}\n\n"
        f"You are one specialty team with {experts_per_team} virtual experts. "
        "Analyze the case independently, identify supporting and refuting evidence "
        "for every option, and end with your preferred option."
    )
    specialty_reports = []
    for index in range(max(1, team_count - 2)):
        specialty_reports.append(_call(
            handler,
            f"You are Specialty Team {index + 1} in a multidisciplinary medical consultation.",
            specialty_prompt,
            max_tokens=1200,
        ))

    evidence = "\n\n".join(
        f"Specialty Team {i + 1}:\n{report}"
        for i, report in enumerate(specialty_reports)
    )
    final_report = _call(
        handler,
        "You are the Final Review and Decision Team in a medical MDT.",
        f"""Question: {question}
Options: {options}
Initial assessment:
{initial}

Specialty reports:
{evidence}

Resolve disagreements, weigh supporting and refuting evidence, and produce a
concise final clinical analysis. Do not invent patient facts.""",
        max_tokens=1800,
    )
    formatted = _call(
        handler,
        "You are a strict answer-formatting module.",
        f"Final MDT report:\n{final_report}\n\nOutput only `Option: A`, `Option: B`, `Option: C`, `Option: D`, or `Option: E`.",
        max_tokens=20,
    )
    answer = _answer_letter(formatted)
    return {
        "answer": answer,
        "route": "Advanced",
        "recruitment": recruitment,
        "initial_assessment": initial,
        "specialty_reports": specialty_reports,
        "final_report": final_report,
        "formatted_output": formatted,
    }


def alrpo_decode(qid, realqid, question, options, gold_answer, handler, args,
                 dataobj, few_shot_examples):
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
        result, fail_clean, fail_try = fully_decode(
            qid, realqid, question, options, gold_answer,
            handler, args, dataobj,
        )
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
        "mdt": advanced,
        "raw_output": advanced["formatted_output"],
    }, False, False
