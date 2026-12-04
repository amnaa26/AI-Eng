"""
Part C: LLM + RAG over MCP, on many topics, plus the "not in the documents" test

    uv run python assignment/part_c_llm_rag.py              # everything
    uv run python assignment/part_c_llm_rag.py --quick      # 2 questions only

The flow for every question (one-shot, like steps/04_rag.py):

    user question
      -> [LLM call 1]  LLM sees the question + MCP tool list, picks a tool + arguments
      -> [MCP]         the app sends tools/call to the server, which searches ChromaDB
      -> context       the retrieved passages come back as text
      -> [LLM call 2]  LLM writes the answer from that context only

For questions whose answer is NOT in the café documents, two answers are
compared:
    baseline  = the starter's prompt ("Answer using only the reference ...")
    grounded  = the safeguarded prompt below + an application-level distance check

Results are written to outputs/part_c_results.md.
"""

import argparse
import asyncio
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
OUT = Path(__file__).parent.parent / "outputs" / "part_c_results.md"

SERVER = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))

# Six answerable questions, each about a different café topic.
QUESTIONS = [
    ("Opening hours", "What time do you close on Saturday?"),
    ("Drinks menu / prices", "How much does a cafe latte cost?"),
    ("Dietary needs", "Is there anything vegan I can eat?"),
    ("Working / FAQ", "Can I work on my laptop there on a Friday evening?"),
    ("Location / access", "How do I get to the cafe from the station?"),
    ("History", "Why is the cafe called The Wandering Kettle?"),
]

# Not answerable from the documents.
UNANSWERABLE = [
    "Do you offer a kids' birthday party package?",
    "What is the capital of France?",
]

# --- Safeguard 1 (prompt level) -------------------------------------------
BASELINE_PROMPT = """Answer the question using only the reference material below.

[Reference]
{context}

[Question]
{question}

[Answer]"""

GROUNDED_PROMPT = """You answer questions about The Wandering Kettle café using ONLY the reference material below.

Rules:
- If the reference material does not clearly contain the answer, reply exactly:
  "Sorry, that information is not in the café documents." and then, if useful, mention what related information IS available.
- Do not use outside knowledge. Do not guess or invent policies, prices, or services.
- When you do answer, name the source file you used, e.g. (source: faq.txt).

[Reference]
{context}

[Question]
{question}

[Answer]"""

# --- Safeguard 2 (application level) --------------------------------------
# If even the closest passage is this far away, the question is off-topic and
# the LLM is not asked at all. Measured: on-topic questions score 0.09-0.22.
MAX_DISTANCE = 0.23
NOT_FOUND = "Sorry, that information is not in the café documents."


def to_ollama_format(tools: list) -> list[dict]:
    return [{"type": "function", "function": {
        "name": t.name, "description": t.description, "parameters": t.input_schema}} for t in tools]


def best_distance(context: str) -> float:
    """Read the smallest 'distance: 0.123' printed by the search tools."""
    found = [float(d) for d in re.findall(r"distance: ([0-9.]+)", context)]
    return min(found) if found else 1.0


def write(prompt_template: str, context: str, question: str) -> str:
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt_template.format(context=context, question=question)}],
        think=False,
        options={"temperature": 0},
    )
    return response.message.content.strip()


async def retrieve(session, tools, question: str, log) -> tuple[str, dict, str]:
    """LLM call 1 + MCP call. Returns (tool name, arguments, context)."""
    t0 = time.time()
    decision = ollama.chat(model=MODEL, messages=[{"role": "user", "content": question}],
                           tools=tools, options={"temperature": 0})
    calls = decision.message.tool_calls
    if not calls:
        log(f"- **LLM decision** ({time.time() - t0:.0f}s): no tool call, answered directly")
        return "", {}, decision.message.content or ""
    name, args = calls[0].function.name, dict(calls[0].function.arguments)
    log(f"- **LLM decision** ({time.time() - t0:.0f}s): `{name}({args})`")

    result = await session.call_tool(name, args)                    # MCP tools/call
    context = result.content[0].text if result.content else ""
    first = context.splitlines()[0] if context else "(empty)"
    log(f"- **MCP tools/call** -> {len(context)} chars, isError={result.is_error}, top hit: `{first}`")
    return name, args, context


async def main(quick: bool) -> None:
    lines = [f"# Part C results (model: {MODEL})\n"]

    def log(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    questions = QUESTIONS[:1] if quick else QUESTIONS
    unanswerable = UNANSWERABLE[:1] if quick else UNANSWERABLE

    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write_stream):
        async with ClientSession(read, write_stream) as session:
            await session.initialize()
            tools = to_ollama_format((await session.list_tools()).tools)
            log(f"Tools offered to the LLM: {[t['function']['name'] for t in tools]}\n")

            log("## Answerable questions (grounded prompt)\n")
            for i, (topic, question) in enumerate(questions, 1):
                log(f"### Q{i}. [{topic}] {question}\n")
                name, args, context = await retrieve(session, tools, question, log)
                t0 = time.time()
                answer = write(GROUNDED_PROMPT, context, question) if name else context
                log(f"- **LLM answer** ({time.time() - t0:.0f}s):\n\n> " + answer.replace("\n", "\n> ") + "\n")

            log("## Questions NOT answerable from the documents\n")
            for question in unanswerable:
                log(f"### {question}\n")
                name, args, context = await retrieve(session, tools, question, log)
                dist = best_distance(context)
                log(f"- closest distance: {dist:.3f} (threshold {MAX_DISTANCE})")

                baseline = write(BASELINE_PROMPT, context, question) if name else context
                log("- **Baseline prompt (starter)**:\n\n> " + baseline.replace("\n", "\n> ") + "\n")

                if dist > MAX_DISTANCE:
                    guarded = NOT_FOUND + " (blocked by the distance check; the LLM was not asked)"
                else:
                    guarded = write(GROUNDED_PROMPT, context, question)
                log("- **Grounded prompt + distance check**:\n\n> " + guarded.replace("\n", "\n> ") + "\n")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    asyncio.run(main(parser.parse_args().quick))
