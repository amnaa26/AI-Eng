"""
Part C follow-up: does the Part A improvement (section chunks) fix wrong answers?

    uv run python assignment/part_c_context_compare.py

In part_c_llm_rag.py the LLM chose the whole-file `search` tool and got
4,500-7,600 characters of context. With that much noise the 1.7B model gave
wrong or self-contradicting answers to some questions. Here the tool choice is
fixed, so only the CONTEXT changes, and the answers are compared:

    A) search(query, top_k=5)            -> whole files   (starter)
    B) search_sections(query, top_k=3)   -> short sections (improvement)

Both go through MCP and use the same grounded prompt. Output:
outputs/part_c_context_compare.md
"""

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

sys.path.insert(0, str(Path(__file__).parent))
from part_c_llm_rag import GROUNDED_PROMPT, MODEL  # noqa: E402

OUT = Path(__file__).parent.parent / "outputs" / "part_c_context_compare.md"
SERVER = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))

# The questions answered badly in part_c_results.md, with the correct answer.
QUESTIONS = [
    ("Is there anything vegan I can eat?",
     "Yes: roasted vegetable & hummus sandwich, mushroom toast without butter, rice porridge, yuzu soda (allergens.txt)"),
    ("Can I work on my laptop there on a Friday evening?",
     "Only before 6pm: after six on Friday/Saturday laptops are put away (faq.txt)"),
    ("What time do you close on Saturday?", "22:00 (hours_access.txt)"),
]


async def main() -> None:
    lines = [f"# Part C follow-up: whole-file vs section context (model: {MODEL})\n"]

    def log(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            for question, expected in QUESTIONS:
                log(f"## {question}\n\n*Correct answer from the documents:* {expected}\n")
                for label, tool, args in [
                    ("A) whole files: search(top_k=5)", "search", {"query": question, "top_k": 5}),
                    ("B) sections: search_sections(top_k=3)", "search_sections", {"query": question, "top_k": 3}),
                ]:
                    result = await session.call_tool(tool, args)
                    context = result.content[0].text
                    t0 = time.time()
                    answer = ollama.chat(
                        model=MODEL,
                        messages=[{"role": "user", "content": GROUNDED_PROMPT.format(context=context, question=question)}],
                        think=False, options={"temperature": 0},
                    ).message.content.strip()
                    log(f"**{label}**: {len(context)} chars of context, answered in {time.time() - t0:.0f}s\n")
                    log("> " + answer.replace("\n", "\n> ") + "\n")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written to {OUT}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
