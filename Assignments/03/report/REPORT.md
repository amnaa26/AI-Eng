# Building a Knowledge Assistant Bot — The Wandering Kettle

**MCP · RAG · ReAct Agents — Practical Assignment Report**

Setup: Windows 11, Python 3.14, ChromaDB, the MCP Python SDK 2.0, and Ollama with `qwen3:1.7b` (plus `qwen3:4b` for comparison). Everything runs on a CPU only. All quoted outputs are in the repository's `outputs/` and `traces/` folders.

## 1. Architecture

The user's question goes to an **MCP client**: a one-shot pipeline in Part C, and the ReAct loop in Part D. The client sends the question and the tool list to the LLM. When the LLM asks for a tool, the **application** validates the request and sends a JSON-RPC `tools/call` over stdio to the **MCP server** (`src/server/main.py`). The server embeds the query, searches ChromaDB, and returns text with its source. That text goes back to the LLM.

The server exposes four tools:

| Tool | Arguments | Returns |
|---|---|---|
| `search` | `query`, `top_k=5` | Whole files (starter) |
| `search_sections` | `query`, `top_k=3`, `source` | Headed sections with metadata (new) |
| `list_documents` | none | File names |
| `get_document` | `name` | One file |

## 2. Part A — RAG pipeline

The pipeline is in `steps/01_chromadb.py` and `src/server/indexer.py`:

- **Load.** The 7 `.txt` files are read.
- **Embed.** `multilingual-e5-small` maps each text to a 384-number vector.
- **Store.** `collection.add()` saves the vectors in a persistent ChromaDB collection.
- **Search.** `collection.query()` embeds the question and returns the *k* nearest vectors by cosine distance. A hand calculation with numpy gave 0.194215, identical to ChromaDB's value.

The **embedding model** turns meaning into geometry. The **vector database** stores vectors with their text and metadata and finds nearest neighbours. **Similarity search** ranks the stored items by distance to the question. **Top-K** sets how many results are passed on, trading coverage against noise.

**Semantic beats keyword matching.** For "Can I bring my **pet**?", a keyword match picked `faq/TAKEAWAY`, because "**bring** your own container" shares a word. Semantic search found `faq/ANIMALS`: "Dogs are welcome on the terrace". "Suitable for a **toddler**?" matched no keywords, but semantic search found `faq/CHILDREN`.

**Improvement: section chunking with metadata.** Each ALL-CAPS heading and its paragraph became one chunk, prefixed with the document title and heading. That gives 35 chunks, each tagged with `source`, `section`, and `title`, stored in a second collection, `sections`. Ten test questions were run against both collections (`outputs/part_a_results.md`):

| Top-1 result | Whole files | Sections |
|---|---|---|
| Correct file | 10/10 | 10/10 |
| Correct section | n/a | 9/10 |
| Characters sent to the LLM | 1,544 | 370 |
| Share that answers the question | 20% | 71% |

The one miss was "Can I charge my laptop?", which returned *CAN I STAY AND WORK?* instead of *POWER OUTLETS*. For "Is there wifi and can I pay by card?", top_k=1 found one of the two needed sections, while top_k=3 found both. Smaller context also improved answers: in Part C, a wrong vegan answer became correct, and responses came 4–5× faster.

## 3. Part B — MCP

**Raw JSON-RPC** (`steps/02_mcp_raw.py`). MCP over stdio is one JSON message per line. The initialization exchange has three messages:

1. The client sends an `initialize` request with `id:1`, its protocol version, and its info.
2. The server answers with the same `id:1`, its capabilities, and `serverInfo: rag-search-server`.
3. The client sends `notifications/initialized`. It has no `id`, so there is no reply.

`tools/list` handles **discovery**: it returns each tool's name, description, and `inputSchema`. `tools/call` handles **invocation**: it runs one tool and returns `content` and `isError`.

**SDK** (`steps/03_mcp_sdk.py`). The **server** is `MCPServer("rag-search-server")`, where `@mcp.tool()` turns a function's type hints and docstring into a tool definition. The **client** is `ClientSession`, which provides `initialize()`, `list_tools()`, and `call_tool()`. Two of the server's tools are `search_sections` and `list_documents`.

**One traced call** (`outputs/part_b_mcp_trace.json`, sanitized):

```
→ {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search_sections",
   "arguments":{"query":"can I sit outside with an animal","top_k":2}}}
← {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"[1] source: faq.txt |
   section: ANIMALS (distance: 0.180)\n...Dogs are welcome on the small terrace..."}],"isError":false}}
```

1. The client writes the request to the server's stdin.
2. The SDK checks the arguments against the schema.
3. The function queries ChromaDB.
4. The SDK returns the result with the same `id:3` on stdout.

A bad argument (`top_k: 50`) returns a `result` with `isError: true`. An unknown method returns a JSON-RPC `error` with code `-32601`.

**MCP versus the tool.** MCP only standardizes *how* a client finds tools and asks for one to run. It does not search anything. The search is ordinary ChromaDB code behind the server. Swapping ChromaDB for SQL would not change a single MCP message.

## 4. Part C — LLM + RAG

The one-shot flow in `steps/04_rag.py` and `assignment/part_c_llm_rag.py` goes like this:

1. The user asks a question.
2. **LLM call 1:** the model sees the question and the MCP tools, and returns a tool request such as `search({"query": "cafe latte price"})`.
3. **The application** runs `session.call_tool()`, which sends `tools/call` to the server.
4. The retrieved text comes back.
5. **LLM call 2:** the model writes the answer from that text.

The LLM chooses a tool by reading the tool descriptions. It never runs anything itself.

**Six topics with `qwen3:1.7b`** (`outputs/part_c_results.md`):

- **Correct:** latte price, directions, and the café's name.
- **Garbled:** Saturday hours had the right numbers in odd wording.
- **Wrong:** vegan food ("nothing vegan" right after listing vegan items) and laptop work on Friday evening ("yes", despite the rule against it).

Both wrong answers came from whole-file context of about 7,500 characters. With section context the vegan answer became correct. The laptop answer did not, which is a reasoning limit of the 1.7B model.

**Questions not in the documents.** Neither "kids' birthday party package" nor "capital of France" produced an invented answer. Two safeguards were added anyway:

1. **Prompt:** a grounded prompt that requires a fixed "not in the café documents" reply, forbids outside knowledge, and requires a source.
2. **Application:** a distance threshold. Real questions scored 0.09–0.22, so a best match above 0.23 is refused without asking the LLM.

The threshold only blocks clearly off-topic questions. "Birthday package" scored 0.189, as close as real questions, so the prompt rule is still needed.

## 5. Part D — Iterative ReAct agent

The loop in `src/agent/react_agent.py` is written by hand, with no agent framework:

```
for step in 1..6:
    response = ask_llm(messages, tools)        # REASON: think, choose an action
    if no tool call: check the answer, then return it
    for each tool call:
        result = execute_tool(call)            # ACT: the app validates and calls MCP
        messages += [tool call, tool result]   # OBSERVE: the result goes back to the LLM
return safe stop message
```

**Requirements and safeguards:**

- **History:** `messages` keeps every request and result, and is sent in full each time.
- **Invalid tools and arguments:** invalid tool names and malformed arguments are checked against the MCP schema. Like tool errors and LLM failures, they become error messages the model can read, not crashes.
- **Waste control:** repeated calls are not executed twice, and results are cut to 1,800 characters.
- **Grounding (requirement 20):** the agent nudges the model if it answers without searching. A **citation check** rejects any `(file / SECTION)` that no tool returned, up to twice. If the answer is still ungrounded, the app returns the retrieved text itself.

17 tests with a scripted fake LLM cover these paths, and all 40 tests pass.

**Trace of the challenge request** with `qwen3:1.7b` (`traces/agent_20261204_151642.json`):

| # | LLM decision and arguments | Tool result | Next decision |
|---|---|---|---|
| 1 | Three `search_sections` calls, each adding a guessed `source`: "outside seating" (`top_k` 1), "food menu", "allergens" | Rejected: "unknown argument ['source']" | Retry without `source` |
| 2 | The same three searches | `faq/POWER OUTLETS`, `menu_food/ALL DAY PLATES`, `allergens/NUTS` | Write the answer |
| 3 | Final answer | Rejected: facts without citations | Rewrite |
| 4 | Final answer | Citations verified | Stop |

The food and nut facts are correct and cited. But the seating search missed the terrace, and the model wrongly stated "no outdoor seating". It also never mentioned the cat. `qwen3:4b` searched one topic per step: "outdoor seating" got *CHILDREN*, then "food menu". It answered with exact prices and no invented facts, but it also said outdoor seating was "not stated", and it skipped allergies. Each 4b step took 7–19 minutes, versus 1–2 minutes for the 1.7B model.

**Stopping cases.** "What time do you close on Friday?" took one search. After one invented citation was rejected, the agent answered "22:00 (hours_access.txt / WHEN WE ARE OPEN)". "Kids' birthday package?" took one search, and the agent stopped and said the documents don't mention it.

**One-shot versus ReAct.** One-shot always makes exactly one tool call and cannot react to what came back. ReAct lets the LLM decide at every step whether to act again or stop, with earlier results in its history. In the code:

- **Reasoning and decision** happen in `ask_llm()`, through the model's thinking and whether it returns a tool call.
- **Action** happens in `execute_tool()`.
- **Observation** happens in the `role: "tool"` message added to `messages`.

**Limitation: stopping too early because of a wording gap.** The documents say "terrace", while users say "outside". When one search misses, the model treats "not found" as "doesn't exist" and stops, and nothing checks that every part of the question was covered. There are three fixes:

1. Have the LLM list the sub-questions first, and refuse a final answer until each one has a cited fact.
2. Require a second, differently worded search before anything is reported as missing.
3. Add keyword or synonym search alongside vector search.

## 6. Reproducing

```
uv sync ; ollama pull qwen3:1.7b ; uv run python -m server.indexer
uv run python assignment/part_a_retrieval_eval.py     # Part A
uv run python assignment/part_b_mcp_trace.py          # Part B
uv run python assignment/part_c_llm_rag.py            # Part C
uv run python -m agent.react_agent --demo             # Part D
uv run pytest                                         # 40 tests
```
