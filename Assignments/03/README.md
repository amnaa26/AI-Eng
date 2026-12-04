# The Wandering Kettle — Knowledge Assistant Bot

**RAG · ChromaDB · MCP · Ollama · an iterative ReAct agent**

An assistant that answers questions about *The Wandering Kettle*, a fictional café, from its own documents. It covers the menu, prices, allergens, opening hours, access, FAQs, and staff policies.

It is built in four layers:

| Part | What it adds | Main files |
|---|---|---|
| **A. RAG pipeline** | Embeds the café documents into ChromaDB and retrieves them by meaning. Adds **section-level chunking with metadata** as a measured improvement. | `steps/01_chromadb.py`, `src/server/indexer.py`, `assignment/part_a_retrieval_eval.py` |
| **B. MCP** | Exposes retrieval as MCP tools, shown in raw JSON-RPC and with the official SDK. | `steps/02_mcp_raw.py`, `steps/03_mcp_sdk.py`, `src/server/main.py`, `assignment/part_b_mcp_trace.py` |
| **C. LLM + RAG** | A local LLM picks an MCP tool, then answers from the retrieved context, with safeguards for questions the documents cannot answer. | `steps/04_rag.py`, `src/client/main.py`, `assignment/part_c_llm_rag.py` |
| **D. ReAct agent** | A hand-written reason → act → observe loop that calls tools repeatedly until it has enough evidence. | `src/agent/react_agent.py`, `tests/test_agent.py` |

The starting point is [t-ishii66/mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch). Its original README is kept in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).

---

## Architecture

```
                 ┌──────────────────────── MCP client (this app) ─────────────────────────┐
 user question → │  ReAct loop  ──► ask_llm(messages, tools) ──► Ollama (qwen3:1.7b)       │
                 │     ▲                     │ tool_call {name, arguments}                 │
                 │     │ observation         ▼                                              │
                 │     └── validate + execute_tool ── session.call_tool() ──┐              │
                 └──────────────────────────────────────────────────────────┼──────────────┘
                                         JSON-RPC 2.0 over stdio            │
                 ┌───────────────────────── MCP server ─────────────────────▼──────────────┐
                 │ tools: search · search_sections · list_documents · get_document          │
                 │        │                                                                 │
                 │        ▼  embed query ("query: …") with multilingual-e5-small             │
                 │   ChromaDB (persistent)  ── collections: documents (7) · sections (35)   │
                 └──────────────────────────────────────────────────────────────────────────┘
```

* The **LLM never runs tools.** It only returns a request such as `search_sections({"query": "nut allergy"})`. The application validates that request and sends the MCP `tools/call`.
* **MCP is only the protocol.** The search itself is done by ChromaDB inside the server.

### MCP tools exposed by the server

| Tool | Arguments | What it does |
|---|---|---|
| `search` | `query`, `top_k=5` | Semantic search that returns whole files. This is the starter's tool. |
| `search_sections` | `query`, `top_k=3`, `source=""` | Semantic search over **headed sections**. It returns the source and section metadata and can filter to one file. This is new. |
| `list_documents` | none | Lists the file names. |
| `get_document` | `name` | Returns one whole file. |

---

## Setup

You need Python 3.11 or newer, `uv`, and [Ollama](https://ollama.com). The embedding model, about 470 MB, downloads automatically the first time.

```bash
git clone <this-repo-url>
cd <repo-folder>

pip install uv            # if you don't have it
uv sync                   # creates .venv and installs everything

ollama pull qwen3:1.7b    # local LLM used in Parts C and D
uv run python -m server.indexer   # builds chroma_db/ (documents + sections)
```

> **Windows tip.** If `uv` is "not found" after `pip install uv`, run it as `python -m uv ...` instead. The scripts start the MCP server with the current Python interpreter, so they don't need `uv` on your PATH.

**Docker alternative.** The starter's Docker setup still works:

```bash
docker compose up -d
docker compose exec app uv run python steps/01_chromadb.py
```

### Configuration

| Environment variable | Default | Meaning |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3:1.7b` | Which Ollama model to use. `qwen3:4b` picks tools more reliably but runs slower. |
| `AGENT_MAX_STEPS` | `6` | Maximum ReAct iterations per question. |
| `RAG_CHROMA_PATH` | `./chroma_db` | Where ChromaDB stores its data. |
| `RAG_DEBUG` | unset | Set to `1` to print JSON-RPC traffic in the client. |

---

## Running each part

```bash
# Part A: RAG pipeline
uv run python steps/01_chromadb.py                  # in-memory ChromaDB walkthrough
uv run python assignment/part_a_retrieval_eval.py   # 10 test questions, baseline vs sections

# Part B: MCP
uv run python steps/02_mcp_raw.py                   # raw JSON-RPC, written by hand
uv run python steps/03_mcp_sdk.py                   # the same exchange with the MCP SDK
uv run python assignment/part_b_mcp_trace.py        # traced tools/call + error cases

# Part C: LLM + RAG
uv run python steps/04_rag.py                       # one question, one-shot tool call
uv run python assignment/part_c_llm_rag.py          # 6 topics + unanswerable questions
uv run python -m client.main                        # interactive one-shot client

# Part D: ReAct agent
uv run python -m agent.react_agent                  # the challenge request
uv run python -m agent.react_agent --demo           # multi-tool, one-tool, and not-in-docs cases
uv run python -m agent.react_agent "What time do you close on Friday?"
uv run python -m agent.react_agent -i               # interactive

# Tests (no Ollama needed)
uv run pytest
```

Each script writes evidence for the report into `outputs/`. Agent traces go to `traces/` as JSON.

---

## Results

All numbers come from runs on a CPU-only Windows laptop. Full logs are in `outputs/` and `traces/`.

**Part A: section chunking versus whole files.** Ten test questions were used. Details are in `outputs/part_a_results.md`.

| Metric (top-1 result) | Whole files | Sections + metadata |
|---|---|---|
| Correct file | 10/10 | 10/10 |
| Correct section | n/a | 9/10 |
| Average characters sent to the LLM | 1,544 | 370 |
| Context precision | 20% | 71% |

Semantic search finds answers that keyword matching misses. "Can I bring my **pet**?" leads to `faq/ANIMALS`, and "suitable for a **toddler**?" leads to `faq/CHILDREN`. A multilingual query (Urdu) still reaches the English FAQ.

**Part B: MCP.** `outputs/part_b_mcp_trace.json` is a sanitized wire trace. It covers `initialize`, `tools/list`, two `tools/call`s, a tool error (`isError: true`), and a JSON-RPC protocol error (`-32601`).

**Part C: LLM + RAG** with `qwen3:1.7b`. The six-topic log is in `outputs/part_c_results.md`. Neither unanswerable question produced an invented answer. Switching from whole-file context to section context turned a wrong vegan answer into a correct one and made answers 4–5× faster. See `outputs/part_c_context_compare.md`.

**Part D: ReAct agent.** The challenge request traces are in `outputs/part_d_challenge_*.txt`. The agent searched seating, menu, and allergens. The citation check rejected two uncited drafts before accepting a grounded answer. That answer reports that **cats are not mentioned** in the documents, which only cover dogs on the terrace and assistance animals, rather than inventing a policy.

**Tests:** 40 pass with `uv run pytest`. The agent's safeguards are tested with a scripted fake LLM, so no Ollama is needed.

---

## Project layout

```
├── assignment/              # Part A/B/C evaluation and trace scripts (new)
├── data/documents/          # the 7 café text files that get searched
├── docs/                    # upstream course chapters + upstream README
├── outputs/                 # generated results used in the report
├── report/                  # the assignment report
├── src/
│   ├── agent/react_agent.py # Part D ReAct loop (new)
│   ├── client/main.py       # interactive one-shot MCP client
│   └── server/
│       ├── indexer.py       # files → embeddings → ChromaDB (+ section chunking)
│       ├── main.py          # MCP server and its 4 tools
│       └── config.py
├── steps/01..04_*.py        # the starter's progressive walkthrough
├── tests/                   # pytest suite, including agent safeguard tests
└── traces/                  # JSON traces of agent runs
```

## Changes from the starter

* **Section chunking with metadata.** The indexer now builds a `sections` collection, and the server has a new `search_sections` tool. This is the Part A improvement.
* **ReAct agent.** `src/agent/` adds an explicit loop with argument validation, error handling, duplicate-call detection, a no-evidence guard, a step limit, and JSON traces. It also has a **citation check** that rejects answers citing sections no tool returned, an **evidence-only fallback**, and **tool curation**, which hides the whole-file `search` tool and the `source` filter from the LLM.
* **Part C safeguards.** A grounded prompt and a distance threshold handle questions whose answers are not in the documents.
* **Windows portability.** The MCP server starts with `sys.executable` instead of `uv run`. Temporary folders in the tests tolerate ChromaDB file locks.

## Credits

The café documents and the starter walkthrough come from [mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch) by t-ishii66.
