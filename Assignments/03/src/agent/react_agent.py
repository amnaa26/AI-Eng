"""
Part D: an iterative ReAct agent over the MCP tools

The one-shot client in steps/04_rag.py does this:

    question -> LLM picks ONE tool -> run it -> LLM writes the answer

This agent repeats the decide/act/observe cycle until the LLM has enough
evidence, which is the ReAct pattern (Reason + Act):

    while step < MAX_STEPS:
        decision = ask_llm(messages, tools)        # REASON: think, pick an action
        if decision has no tool call:
            return decision.content                 # stop: final answer
        for call in decision.tool_calls:
            result = execute_tool(call)             # ACT: the app runs the tool over MCP
            messages += [tool_call, tool_result]    # OBSERVE: result goes back to the LLM
    return SAFE_STOP_MESSAGE

The loop is written out by hand on purpose. No agent framework is used, so
every step is visible. The LLM never runs anything itself: it only *asks*
for a tool, and this application validates the request and makes the MCP call.

Usage:
    uv run python -m agent.react_agent                      # the challenge request
    uv run python -m agent.react_agent "What time do you close on Friday?"
    uv run python -m agent.react_agent --demo               # all demo questions
    uv run python -m agent.react_agent -i                   # interactive
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# =============================================================================
# Settings
# =============================================================================

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")

# Hard limit on LLM decisions per question. Stops endless tool loops.
MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "6"))

# Tool results are cut to this length before going back to the LLM.
# Keeps the context from growing too fast on a small local model.
MAX_OBSERVATION_CHARS = 1800

# Where the JSON traces are written (used as evidence in the report).
TRACE_DIR = Path(__file__).parent.parent.parent / "traces"

CHALLENGE_REQUEST = (
    "I'm planning to visit the café with my cat. Can I sit outside, what food "
    "options are available, and are there any allergy considerations I should know about?"
)

SAFE_STOP_MESSAGE = (
    "I could not finish checking the café documents within the step limit, "
    "so I will not guess. Please ask the staff at the register, or ask me a "
    "narrower question."
)

SYSTEM_PROMPT = """You are the question-answering assistant of The Wandering Kettle, a café.
You can ONLY know facts about the café by calling the tools. You know nothing about it otherwise.

How to work:
1. Split the user's request into the separate things you must check.
2. Search each part separately with search_sections and a short, focused query
   (e.g. "opening hours", "food menu", "nut allergy").
3. Read each tool result, then decide what is still missing and call another tool.
   A request with three parts normally needs at least three searches.
4. When every part of the request has been checked, stop calling tools and write the final answer.

Rules for the final answer:
- Use only facts that appear in the tool results. Never invent menu items, prices, or policies.
- After each fact, cite the source exactly as the tool printed it, like (faq.txt / ANIMALS).
  The application checks every citation against the tool results and rejects invented ones.
- If the documents do not mention something the user asked about, say clearly that it is not in the café documents. Do not guess.
- Use this layout:
Confirmed from the café documents:
- ...
Not stated in the documents:
- ...
Suggestion:
- ..."""

# Sent once if the LLM tries to answer before it has looked anything up.
NO_EVIDENCE_NUDGE = (
    "You have not called any tool yet, so you have no evidence. "
    "Call a tool to look up the café documents before answering."
)

# How many times a final answer may be sent back for invented citations.
MAX_GROUNDING_RETRIES = 2

# A bracket that mentions a .txt file, e.g. (faq.txt / ANIMALS), (Source: faq.txt),
# (as stated in menu_food.txt / PASTRY CASE), or several at once:
# (menu_food.txt / ALL DAY PLATES, menu_food.txt / SANDWICHES)
CITATION_GROUP = re.compile(r"\(([^()]*?\.txt[^()]*)\)", re.IGNORECASE)
# One "file.txt / SECTION" inside such a bracket; a section ends at , ; or "and"
ONE_CITATION = re.compile(r"([\w\-]+\.txt)\s*(?:/\s*([^,;]*?))?\s*(?=[,;]|\band\b|$)", re.IGNORECASE)


def find_citations(answer: str) -> list[tuple[str, str]]:
    """All (file, section) citations in the answer; section is '' when not given."""
    return [pair for group in CITATION_GROUP.findall(answer) for pair in ONE_CITATION.findall(group)]
# What the search tools print at the top of each result
RESULT_HEADER = re.compile(r"source: ([\w\-]+\.txt)(?: \| section: (.+?) \(distance)?")


# =============================================================================
# Records kept for the trace
# =============================================================================

@dataclass
class ToolEvent:
    """One action and its observation."""
    tool: str
    arguments: Any
    status: str          # ok | invalid_tool | invalid_arguments | tool_error | duplicate
    observation: str


@dataclass
class Step:
    """One iteration of the loop: what the LLM thought, did, and saw."""
    number: int
    thought: str
    decision: str        # "tool_call" or "final_answer" or "nudged"
    events: list[ToolEvent] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class AgentResult:
    question: str
    answer: str
    stopped_because: str  # final_answer | max_steps
    steps: list[Step]


# =============================================================================
# MCP tools -> Ollama tool format
# =============================================================================

# Tool curation: what the agent does NOT offer the LLM, although the MCP server
# has it. Observed with qwen3:1.7b in every run:
#   - "source" was filled with guesses ("faq.txt" for opening hours, "SEATING"),
#     which filtered the right answer OUT of the results;
#   - the whole-file "search" tool returned ~7,500 characters of mixed text,
#     which led to wrong answers (Part C).
# The server still offers both; the agent simply does not advertise them.
HIDDEN_TOOLS = {"search"}
HIDDEN_ARGUMENTS = {"search_sections": {"source"}}


def curate_tools(mcp_tools: list) -> list:
    """Return the MCP tools the agent offers to the LLM, minus hidden tools/arguments."""
    curated = []
    for t in mcp_tools:
        if t.name in HIDDEN_TOOLS:
            continue
        hidden = HIDDEN_ARGUMENTS.get(t.name, set())
        schema = dict(t.input_schema)
        if hidden:
            schema["properties"] = {k: v for k, v in schema.get("properties", {}).items() if k not in hidden}
            schema["required"] = [k for k in schema.get("required", []) if k not in hidden]
        curated.append(type("Tool", (), {"name": t.name, "description": t.description,
                                         "input_schema": schema})())
    return curated


def to_ollama_tools(mcp_tools: list) -> list[dict]:
    """Repack the MCP tool definitions (from tools/list) for Ollama."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema,
            },
        }
        for t in mcp_tools
    ]


# =============================================================================
# Checking what the LLM asked for (the application is in charge, not the LLM)
# =============================================================================

JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool}


def validate_arguments(schema: dict, raw_args: Any) -> tuple[dict | None, str | None]:
    """
    Check the LLM's arguments against the tool's MCP inputSchema.

    Small models often send malformed arguments, e.g. a JSON string instead of
    an object, an unknown key, a missing required key, or top_k as "3".
    Safe fixes are applied (a numeric string becomes an int); anything else is
    rejected with a message the LLM can read and correct.

    Returns:
        (clean_arguments, None) when valid, or (None, error_message).
    """
    # 1. Arguments must be a JSON object
    args = raw_args
    if args is None:
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return None, f"arguments are not valid JSON: {raw_args!r}"
    if not isinstance(args, dict):
        return None, f"arguments must be a JSON object, got {type(args).__name__}"

    properties: dict = schema.get("properties", {})
    required: list = schema.get("required", [])

    # 2. No unknown keys
    unknown = [k for k in args if k not in properties]
    if unknown:
        return None, f"unknown argument(s) {unknown}. Allowed: {list(properties)}"

    # 3. Every required key is present
    missing = [k for k in required if k not in args]
    if missing:
        return None, f"missing required argument(s) {missing}"

    # 4. Types match (with one safe repair: "3" -> 3 for integers)
    clean: dict = {}
    for key, value in args.items():
        expected = properties[key].get("type")
        if expected == "integer" and isinstance(value, str) and value.strip().lstrip("-").isdigit():
            value = int(value)
        if expected == "integer" and isinstance(value, float) and value.is_integer():
            value = int(value)
        python_type = JSON_TYPES.get(expected)
        if python_type and (not isinstance(value, python_type) or
                            (expected == "integer" and isinstance(value, bool))):
            return None, f"argument '{key}' must be {expected}, got {value!r}"
        clean[key] = value

    return clean, None


async def execute_tool(
    session: Any,
    schemas: dict[str, dict],
    name: str,
    raw_args: Any,
    seen: dict[str, str],
) -> ToolEvent:
    """
    Run one tool call that the LLM asked for, over MCP, safely.

    Every failure is turned into an observation (text) instead of a crash, so
    the LLM can see what went wrong and try again on the next iteration.
    """
    # Invalid tool name: the LLM made up a tool that the server does not have
    if name not in schemas:
        return ToolEvent(name, raw_args, "invalid_tool",
                         f"ERROR: there is no tool named '{name}'. "
                         f"Available tools: {', '.join(schemas)}.")

    # Malformed arguments
    args, error = validate_arguments(schemas[name], raw_args)
    if error:
        return ToolEvent(name, raw_args, "invalid_arguments",
                         f"ERROR: {error}. Fix the arguments and call {name} again.")

    # Repeated call: do not waste a step running the same search again
    key = f"{name}:{json.dumps(args, sort_keys=True)}"
    if key in seen:
        return ToolEvent(name, args, "duplicate",
                         "NOTE: you already made this exact call; its result is earlier in "
                         "the conversation. Use a different query, or write the final answer.")

    # The actual MCP request: tools/call
    try:
        result = await session.call_tool(name, args)
    except Exception as exc:  # transport or server crash
        return ToolEvent(name, args, "tool_error", f"ERROR: the tool call failed: {exc}")

    text = "\n".join(getattr(c, "text", "") for c in (result.content or [])).strip()

    # The server reports its own errors with isError=true (e.g. bad source name)
    if result.is_error:
        return ToolEvent(name, args, "tool_error", f"ERROR from tool: {text}")

    if len(text) > MAX_OBSERVATION_CHARS:
        text = text[:MAX_OBSERVATION_CHARS] + "\n...(result truncated)"
    seen[key] = text
    return ToolEvent(name, args, "ok", text or "(the tool returned nothing)")


# =============================================================================
# The LLM call (REASON)
# =============================================================================

def ask_llm(messages: list[dict], tools: list[dict]) -> Any:
    """
    One LLM decision. Ollama returns either tool_calls (an action) or plain
    content (the final answer). Thinking stays on: qwen3 chooses tools much
    more reliably when it reasons first, and the thinking text is the
    'Thought' part of the ReAct trace.
    """
    import ollama

    return ollama.chat(
        model=MODEL,
        messages=messages,
        tools=tools,
        think=True,
        options={"temperature": 0, "num_ctx": 8192},
    )


# =============================================================================
# The ReAct loop
# =============================================================================

async def run_agent(
    question: str,
    session: Any,
    mcp_tools: list,
    llm: Callable[[list[dict], list[dict]], Any] = ask_llm,
    max_steps: int = MAX_STEPS,
    verbose: bool = True,
) -> AgentResult:
    """
    Answer one question with the ReAct loop.

    Args:
        question: the user's request
        session: a connected MCP ClientSession (anything with call_tool works)
        mcp_tools: the Tool objects from session.list_tools()
        llm: the decision function, replaceable in tests
        max_steps: the most LLM decisions allowed before a safe stop
        verbose: print the trace as it happens
    """
    offered = curate_tools(mcp_tools)
    ollama_tools = to_ollama_tools(offered)
    # Arguments are validated against the SAME curated schemas the LLM saw.
    schemas = {t.name: t.input_schema for t in offered}

    # The conversation history. It grows every iteration and is sent in full
    # each time, so the LLM always sees every earlier action and observation.
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    steps: list[Step] = []
    seen: dict[str, str] = {}
    nudged = False
    grounding_retries = 0

    def say(text: str = "") -> None:
        if verbose:
            print(text, flush=True)

    say(f"\nQUESTION: {question}")

    for number in range(1, max_steps + 1):
        # ---------------------------------------------------------------- REASON
        started = time.time()
        try:
            response = llm(messages, ollama_tools)
        except Exception as exc:  # Ollama not running, model missing, timeout ...
            say(f"\nSTOPPED : the LLM call failed: {exc}")
            return AgentResult(question, f"{SAFE_STOP_MESSAGE} (LLM error: {exc})", "llm_error", steps)
        message = response.message
        thought = (getattr(message, "thinking", None) or "").strip()
        tool_calls = message.tool_calls or []
        step = Step(number, thought, "tool_call" if tool_calls else "final_answer")

        say(f"\n{'=' * 72}\nITERATION {number}  ({time.time() - started:.1f}s)\n{'=' * 72}")
        if thought:
            say(f"THOUGHT : {shorten(thought, 600)}")

        # ------------------------------------------------- no tool call -> stop?
        if not tool_calls:
            answer = (message.content or "").strip()

            # Guard: an answer before any tool was even tried has no evidence
            # behind it. Ask once more to look things up first.
            tried_a_tool = any(st.events for st in steps)
            if not tried_a_tool and not nudged:
                nudged = True
                step.decision = "nudged"
                say("DECISION: answered without any evidence -> nudged to use a tool")
                messages.append({"role": "assistant", "content": answer})
                messages.append({"role": "user", "content": NO_EVIDENCE_NUDGE})
                steps.append(step)
                continue

            # Guard: every citation must point at something a tool returned.
            # Small models like to invent "(faq.txt / MENU)". Send it back.
            problems = check_citations(answer, steps)
            if problems and grounding_retries < MAX_GROUNDING_RETRIES:
                grounding_retries += 1
                step.decision = "rejected_ungrounded"
                say(f"DECISION: final answer REJECTED by grounding check: {'; '.join(problems)}")
                messages.append({"role": "assistant", "content": answer})
                messages.append({"role": "user", "content": grounding_feedback(problems, steps)})
                steps.append(step)
                continue

            if problems:
                # Out of retries. The LLM's text cannot be trusted, so the
                # application answers with the retrieved evidence itself.
                say("DECISION: still ungrounded after retries -> evidence-only answer from the app")
                steps.append(step)
                return AgentResult(question, evidence_only_answer(steps), "evidence_only", steps)

            say("DECISION: final answer (no more tool calls, citations verified)")
            steps.append(step)
            return AgentResult(question, answer, "final_answer", steps)

        # ---------------------------------------------------------------- ACT
        # Record the assistant's tool request in the history first...
        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {"function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in tool_calls
            ],
        })

        for call in tool_calls:
            name = call.function.name
            say(f"ACTION  : {name}({json.dumps(call.function.arguments, ensure_ascii=False)})")

            event = await execute_tool(session, schemas, name, call.function.arguments, seen)
            step.events.append(event)

            # ------------------------------------------------------- OBSERVE
            # ...then the result, as a role="tool" message, so the next
            # decision can build on it.
            messages.append({"role": "tool", "tool_name": name, "content": event.observation})
            say(f"RESULT  : [{event.status}] {shorten(event.observation, 500)}")

        step.seconds = round(time.time() - started, 1)
        steps.append(step)
        say("NEXT    : result sent back to the LLM to decide the next action")

    # Out of steps: stop safely instead of guessing.
    say(f"\nSTOPPED : reached the limit of {max_steps} steps")
    return AgentResult(question, SAFE_STOP_MESSAGE, "max_steps", steps)


def check_citations(answer: str, steps: list[Step]) -> list[str]:
    """
    The grounding check: compare the answer's citations with the evidence.

    Evidence is what successful tool calls returned:
      - search_sections results give (file, SECTION) pairs,
      - search results and get_document give whole files (any section is fine).

    Returns a list of problems; an empty list means the answer is grounded.
    """
    whole_files: set[str] = set()
    sections: set[tuple[str, str]] = set()
    for st in steps:
        for e in st.events:
            if e.status != "ok":
                continue
            if e.tool == "get_document" and isinstance(e.arguments, dict):
                whole_files.add(e.arguments.get("name", ""))
            for file, section in RESULT_HEADER.findall(e.observation):
                if section:
                    sections.add((file, normalise_section(section)))
                else:
                    whole_files.add(file)

    retrieved_files = whole_files | {f for f, _ in sections}
    if not retrieved_files:
        return []  # nothing was retrieved, so there is nothing to cite (e.g. "not in documents")

    problems = []
    citations = find_citations(answer)
    for file, section in citations:
        if file not in retrieved_files:
            problems.append(f"'{file}' was never retrieved")
        elif section.strip() and file not in whole_files \
                and (file, normalise_section(section)) not in sections:
            problems.append(f"'{file} / {section.strip()}' is not a section any tool returned")

    if not citations and confirmed_bullets(answer):
        problems.append("the answer states confirmed facts but cites no sources")
    return problems


def confirmed_bullets(answer: str) -> list[str]:
    """The non-empty bullet points under 'Confirmed ...', up to 'Not stated'."""
    lower = answer.lower()
    start = lower.find("confirmed")
    if start == -1:
        return []
    end = lower.find("not stated", start)
    block = answer[start:end if end != -1 else len(answer)]
    bullets = [ln.strip("-*• ").strip() for ln in block.splitlines()[1:] if ln.strip().startswith(("-", "*", "•"))]
    return [b for b in bullets if b and b.lower().rstrip(".") not in ("none", "nothing", "n/a")]


def normalise_section(name: str) -> str:
    """'**Can I stay and work?**' -> 'CAN I STAY AND WORK'"""
    return re.sub(r"[^A-Z ]", "", name.upper()).strip()


def evidence_only_answer(steps: list[Step], per_section: int = 450) -> str:
    """
    Last-resort answer built by the application, not the LLM: quote every
    section the tools returned, with its source. Nothing here can be invented.
    """
    quoted: dict[tuple[str, str], str] = {}
    for st in steps:
        for e in st.events:
            if e.status != "ok":
                continue
            # Split "[1] source: X | section: Y (distance: d)\n<text>" blocks
            for block in re.split(r"\n(?=\[\d+\] source: )", e.observation):
                header = RESULT_HEADER.search(block)
                if not header or not header.group(2):
                    continue
                key = (header.group(1), header.group(2))
                # Drop the "[1] source: ..." line, then the "title\nHEADING" lines
                rest = block.split("\n", 1)[1] if "\n" in block else ""
                body = rest.split("\n\n", 1)[-1].strip()
                quoted.setdefault(key, " ".join(body.split())[:per_section])

    if not quoted:
        return SAFE_STOP_MESSAGE
    lines = ["I could not write a summary whose sources check out, so here is exactly "
             "what the café documents I retrieved say:\n"]
    for (file, section), body in quoted.items():
        lines.append(f"- ({file} / {section}) {body}")
    lines.append("\nAnything you asked about that is not quoted above is not stated in "
                 "the documents I retrieved. Please check with the staff.")
    return "\n".join(lines)


def grounding_feedback(problems: list[str], steps: list[Step]) -> str:
    """Tell the LLM exactly what is wrong and which citations it may use."""
    allowed = []
    for st in steps:
        for e in st.events:
            if e.status == "ok":
                for file, section in RESULT_HEADER.findall(e.observation):
                    pair = f"({file} / {section.strip()})" if section else f"({file})"
                    if pair not in allowed:
                        allowed.append(pair)
    return (
        "The application rejected your answer because of these citation problems: "
        + "; ".join(problems)
        + ". Put a citation in brackets after EVERY fact. The only citations you may use are: "
        + ", ".join(allowed)
        + ". If you still need information for part of the question, call search_sections now. "
        "Otherwise rewrite the final answer, and put anything you could not find under "
        "'Not stated in the documents'."
    )


def shorten(text: str, limit: int) -> str:
    """One line, cut to a length that fits on screen."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit] + " ..."


def save_trace(result: AgentResult, max_steps: int = MAX_STEPS) -> Path:
    """Write the full trace as JSON, for the report."""
    TRACE_DIR.mkdir(exist_ok=True)
    path = TRACE_DIR / f"agent_{datetime.now():%Y%m%d_%H%M%S}.json"
    data = {
        "model": MODEL,
        "max_steps": max_steps,
        "question": result.question,
        "stopped_because": result.stopped_because,
        "tool_calls": sum(len(s.events) for s in result.steps),
        "steps": [
            {
                "iteration": s.number,
                "decision": s.decision,
                "thought": s.thought,
                "actions": [
                    {"tool": e.tool, "arguments": e.arguments,
                     "status": e.status, "observation": e.observation}
                    for e in s.events
                ],
            }
            for s in result.steps
        ],
        "final_answer": result.answer,
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# =============================================================================
# Running it
# =============================================================================

DEMO_QUESTIONS = [
    # Needs several tool calls (seating/animals, food, allergies)
    CHALLENGE_REQUEST,
    # Needs one tool call, then it stops and answers
    "What time do you close on Friday?",
    # Not in the documents: must say so instead of inventing
    "Do you have a kids' birthday party package?",
]


async def main_async(questions: list[str], interactive: bool, max_steps: int) -> None:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "server.main"],
        env=dict(os.environ),
    )

    print(f"ReAct agent | model: {MODEL} | max steps: {max_steps}")
    async with stdio_client(server, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            print(f"MCP tools: {[t.name for t in tools]}")

            async def answer(q: str) -> None:
                result = await run_agent(q, session, tools, max_steps=max_steps)
                print(f"\n{'#' * 72}\nFINAL ANSWER ({result.stopped_because}, "
                      f"{sum(len(s.events) for s in result.steps)} tool calls)\n{'#' * 72}")
                print(result.answer)
                print(f"\ntrace saved to {save_trace(result, max_steps)}")

            for q in questions:
                await answer(q)

            while interactive:
                try:
                    q = input("\nQuestion (or 'quit'): ").strip()
                except EOFError:
                    break
                if q.lower() in ("quit", "exit"):
                    break
                if q:
                    await answer(q)


def main() -> None:
    parser = argparse.ArgumentParser(description="Iterative ReAct agent over MCP tools")
    parser.add_argument("question", nargs="?", help="question to ask (default: the challenge request)")
    parser.add_argument("--demo", action="store_true", help="run all demo questions")
    parser.add_argument("-i", "--interactive", action="store_true", help="keep asking questions")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()

    if args.demo:
        questions = DEMO_QUESTIONS
    elif args.question:
        questions = [args.question]
    elif args.interactive:
        questions = []
    else:
        questions = [CHALLENGE_REQUEST]

    asyncio.run(main_async(questions, args.interactive, args.max_steps))


if __name__ == "__main__":
    main()
