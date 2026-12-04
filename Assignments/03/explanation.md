# Explanation — how this assignment was built (and how to do it yourself)

This is your study guide. It walks through every part of the assignment in order. For each part it explains **what the code does**, **why**, **what to run**, and **what to say in the report and video**. Read it next to the code.

> Tip: run every command yourself while reading. The point of the assignment is that you can explain it, not just show it working.

---

## 0. Setting up (what was done, step by step)

1. **Cloned the starter repo.** It came from <https://github.com/t-ishii66/mcp-rag-from-scratch>. Its files were moved into this folder, and its git history was removed so this becomes *your* repo. The upstream README is kept in `docs/UPSTREAM_README.md`.
2. **Chose to run natively on Windows instead of Docker.** Docker Desktop wasn't running, and native is simpler to debug from VS Code. Both work.
3. **Installed `uv`.** This is the Python package manager the starter uses.
   ```powershell
   python -m pip install --user uv
   python -m uv sync          # reads pyproject.toml + uv.lock, creates .venv
   ```
   `uv` was installed but its folder is not on your PATH. That's why every command here uses `python -m uv ...` or calls `.venv\Scripts\python.exe` directly.
4. **Installed Ollama.** It runs the LLM locally, so no API key or cost is needed.
   ```powershell
   winget install Ollama.Ollama
   ollama pull qwen3:1.7b     # about 1.4 GB, the model the starter recommends
   ```
   If `ollama` isn't recognised, open a new terminal. You can also run it from `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`. The Ollama server must be running. The tray app starts it, or you can run `ollama serve`.
5. **Built the vector database.**
   ```powershell
   .venv\Scripts\python.exe -m server.indexer
   ```
6. **Fixed one Windows problem.** The starter starts the MCP server with the command `uv run python -m server.main`. That fails when `uv` isn't on PATH. I changed every place that starts the server (steps 2–4, the client, and the integration test) to use `sys.executable`, which means "the Python that is running me right now". That's always the project's `.venv` Python. This is a good point to mention in the report as a portability fix.

### How to run anything

From the project folder in PowerShell:

```powershell
.venv\Scripts\python.exe <script>          # same as "uv run python <script>"
.venv\Scripts\python.exe -m pytest         # run all 40 tests
```

---

## PART A — The RAG pipeline

### A.1 What "RAG" means

**R**etrieval-**A**ugmented **G**eneration has two halves:

1. **Retrieval:** find the pieces of your own documents that relate to the question.
2. **Generation:** give those pieces to an LLM and have it write the answer *from them*.

The café is fictional on purpose. The LLM cannot know its opening hours from training, so a correct answer proves retrieval worked.

### A.2 How documents are loaded, embedded, stored, and searched (task 2)

Open `steps/01_chromadb.py`. It is the whole pipeline in four ChromaDB calls.

| Stage | Code | What happens |
|---|---|---|
| **Load** | `DOCUMENTS_PATH.glob("*.txt")` then `read_text()` | Each of the 7 `.txt` files is read. One file becomes one document. |
| **Embed** | `SentenceTransformerEmbeddingFunction("intfloat/multilingual-e5-small")` | The embedding model turns text into a list of **384 numbers** (a vector). Texts with similar meaning get vectors that point in similar directions. |
| **Store** | `client.create_collection(...)` then `collection.add(ids=..., documents=...)` | ChromaDB calls the embedding function itself and stores each vector with its text and id. |
| **Search** | `collection.query(query_texts=[...], n_results=k)` | The question is embedded with the same model. ChromaDB returns the k stored vectors closest to it, with their **distance**. |

Two details to mention:

* **E5 prefixes.** This model was trained so stored text starts with `passage: ` and questions start with `query: `. Both the indexer and the server add these.
* **Distance = cosine distance**, which is 1 minus cosine similarity. Smaller means closer. Step [5] of `01_chromadb.py` recomputes it by hand with numpy, and the numbers match exactly (0.194215).

The persistent version used by everything else is `src/server/indexer.py`. It writes to `chroma_db/` on disk with `PersistentClient`, so the database is built once and reused.

### A.3 Testing questions (task 3)

Run:

```powershell
.venv\Scripts\python.exe assignment\part_a_retrieval_eval.py
```

It asks 10 questions. For each one it prints the retrieved document, the distance, and whether it is relevant. The relevance check compares against an expected file and section that were written down **before** running the search. The results are saved in `outputs/part_a_results.md`. Use that table in the report and show it in the video.

### A.4 Key concepts in your own words (task 4)

* **Embedding model** (`multilingual-e5-small`): converts text into vectors so that *meaning* becomes *geometry*. "Can I bring my pet?" lands near "Dogs are welcome on the terrace" even with no shared words. It is multilingual, so even an Urdu question finds the English FAQ.
* **Vector database** (ChromaDB): stores the vectors plus the original text and metadata, and finds the nearest vectors to a query vector quickly.
* **Similarity search**: compare the question's vector with every stored vector using cosine distance, then sort by closeness.
* **Top-K retrieval**: return only the K closest results. A small K gives focused but possibly incomplete context. A large K gives more coverage but more noise and a longer prompt for the LLM.

**Example where semantic search beats keyword matching.** This comes from section [3] of the Part A output:

| Question | Keyword match finds | Semantic search finds |
|---|---|---|
| "Can I bring my **pet**?" | `faq / TAKEAWAY`, because "**bring** your own container" shares a word | `faq / ANIMALS` ✔ |
| "Is the place suitable for a **toddler**?" | nothing, since no shared words | `faq / CHILDREN` ✔ |
| "Can I pay with my **phone**?" | `allergens / WITHOUT MILK`, because it shares "with" | `faq / PAYMENT` ✔ (QR payment apps) |

Keyword search matches *spelling*. Embedding search matches *meaning*.

### A.5 The improvement: section chunking + metadata (task 5)

**The problem.** The starter stores each whole file as one vector. Ask "Is there wifi?" and you get *all* of `faq.txt`: work policy, payment, animals, children, and so on. Only about 8% of that text answers the question. The LLM has to dig through noise, and the prompt gets long, which matters for a small 1.7B model.

**The fix**, in `src/server/indexer.py` → `split_into_sections()`:

1. The café files use ALL-CAPS headings such as `ANIMALS`, `NUTS`, and `WHEN WE ARE OPEN`. `is_heading()` detects them.
2. Each heading and its paragraph become **one chunk**. The 7 files become **35 sections**.
3. Each chunk starts with its document title and heading. This is called a *contextual chunk header*, and it means the chunk still makes sense on its own.
4. Each chunk gets **metadata**: `source`, `section`, `title`, and `chunk_index`.
5. The chunks are stored in a second collection called `sections`. The original `documents` collection is kept, so you can compare the two.

The new MCP tool `search_sections` in `src/server/main.py` searches this collection. Its optional `source` argument uses the metadata as a **filter**: `where={"source": "allergens.txt"}`.

**Measured effect.** See the summary table in `outputs/part_a_results.md`:

* The correct file was found in both versions (10/10).
* The correct *section* ranked first in 9 of 10 questions.
* The text handed to the LLM shrank from about 1,544 to about 370 characters, roughly 4× less.
* *Context precision*, meaning the share of the returned text that actually answers the question, rose from about 20% to about 71%.
* **Honest miss.** "Can I charge my laptop?" returned the `CAN I STAY AND WORK?` section instead of `POWER OUTLETS`. It's about laptops but doesn't mention sockets. Using top_k=3 fixes this. Mentioning it shows you checked the results critically.

**The top_k experiment** is section [2] of the output. "Is there wifi and can I pay by card?" needs two sections. With top_k=1 only one comes back (1/2). With top_k=3 both do (2/2). This is why the agent uses top_k=3 by default.

---

## PART B — Exposing retrieval through MCP

### B.1 What MCP is

The **Model Context Protocol** is a *standard way* for an AI application (the **client**) to discover and call tools offered by a separate program (the **server**). On the wire it is just **JSON-RPC 2.0**. Over stdio that means one JSON object per line, written to the server's stdin and read from its stdout.

### B.2 The raw JSON-RPC implementation (tasks 6 and 7)

Run `steps/02_mcp_raw.py`. Its output is saved in `outputs/step2_mcp_raw.txt`. It does the protocol by hand.

**The initialization exchange** has three messages:

1. Client sends the `initialize` **request**, with `id: 1`, its `protocolVersion`, `capabilities`, and `clientInfo`.
2. Server sends a **response** with the same `id: 1`. It contains the agreed `protocolVersion`, the server's `capabilities` (for example `"tools": {...}`), and `serverInfo: {"name": "rag-search-server"}`.
3. Client sends the `notifications/initialized` **notification**. It has **no id**, so the server sends no reply.

Requests have an `id` and get a response with the same `id`. Notifications have no `id` and get no reply.

**`tools/list`** asks the server for its tools. Each tool comes back with a `name`, a `description` (taken from the Python docstring), and an `inputSchema`, which is a JSON Schema of its arguments. **Purpose:** discovery. The client doesn't need to know the tools in advance, and this list is exactly what gets handed to the LLM.

**`tools/call`** asks the server to run one tool: `{"name": "search", "arguments": {...}}`. The result comes back as `content: [{"type": "text", "text": "..."}]` plus `isError`. **Purpose:** invocation.

### B.3 The SDK implementation (tasks 8 and 9)

Run `steps/03_mcp_sdk.py`. The SDK hides the subprocess, ids, and JSON:

```python
async with stdio_client(SERVER) as (read, write):        # starts the server process
    async with ClientSession(read, write) as session:   # the MCP CLIENT
        await session.initialize()                      # initialize + initialized
        tools = (await session.list_tools()).tools      # tools/list
        result = await session.call_tool("search", {...})  # tools/call
```

* **MCP server:** `src/server/main.py`. `mcp = MCPServer("rag-search-server")`, and every function with `@mcp.tool()` becomes a tool. The SDK reads the function's type hints to build `inputSchema` and its docstring to build `description`. `mcp.run()` serves over stdio.
* **MCP client:** the `ClientSession` in `steps/03_mcp_sdk.py`, `steps/04_rag.py`, `src/client/main.py`, and `src/agent/react_agent.py`.
* **Tools exposed (4):** `search`, `search_sections` (new), `list_documents`, and `get_document`.

One detail worth knowing: the server prints its logs to **stderr**, because stdout *is* the protocol channel. A stray `print()` to stdout would corrupt the JSON stream.

### B.4 Tracing one tool call (task 10)

Run `assignment/part_b_mcp_trace.py`. It saves a sanitized trace to `outputs/part_b_mcp_trace.json`. This is the example to put in the report:

```json
// client -> server  (written to the server's stdin)
{"jsonrpc":"2.0","id":3,"method":"tools/call",
 "params":{"name":"search_sections","arguments":{"query":"can I sit outside with an animal","top_k":2}}}

// server -> client  (read from the server's stdout)
{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text",
  "text":"[1] source: faq.txt | section: ANIMALS (distance: 0.180)\n...Dogs are welcome on the small terrace..."}],
  "isError":false}}
```

**The path of the call:**

1. The client serializes the request.
2. It is written to stdin.
3. The server's SDK parses it, looks up `search_sections`, and validates the arguments against the schema.
4. It calls the Python function.
5. The function embeds the query and runs `collection.query()` on ChromaDB.
6. The function formats the text.
7. The SDK wraps the text in a `result` with the same `id: 3`.
8. The result is written to stdout.
9. The client matches it to request 3 by its id.

The script also shows **two kinds of error**:

* **Tool error.** An invalid argument such as `top_k: 50` still gets a normal `result`, but with `"isError": true` and an explanatory message.
* **Protocol error.** An unknown method gets a JSON-RPC `error` object, `{"code": -32601, "message": "Method not found"}`, instead of a result.

### B.5 MCP vs the tool's functionality (task 11)

Say this in your own words: *MCP is the plug, not the appliance.* MCP defines **how** a client finds out which tools exist (`tools/list`) and **how** it asks for one to run (`tools/call`): the message format, ids, the handshake, and error shapes. It does **not** search anything. The search is done by ordinary Python code and ChromaDB inside the server. You could replace ChromaDB with a SQL database, or with a function that reads a file, and the MCP messages would look exactly the same. Equally, any MCP client could use this search tool without knowing it uses ChromaDB.

---

## PART C — Connecting the LLM and RAG

### C.1 The sequence (task 14)

`steps/04_rag.py` and `src/client/main.py` do this:

```
user question
  → LLM call 1: ollama.chat(messages=[question], tools=<MCP tools converted to Ollama format>)
      the LLM returns a tool_call: {"name": "search", "arguments": {"query": "...", "top_k": 5}}
  → MCP tool invocation: session.call_tool(name, arguments)  →  JSON-RPC tools/call  →  ChromaDB
  → retrieved context: the passages come back as text
  → LLM call 2: "Answer using only the reference material below: <context> <question>"
  → final answer
```

How the LLM "selects" a tool: Ollama sends the model the tool **names, descriptions, and parameter schemas**, which come from `tools/list`, converted by `to_ollama_format()`. The model was trained to output a structured `tool_calls` field when a tool fits. It picks a tool by reading the descriptions, which is why the docstrings are written for the model. The LLM does not run the tool. The Python code does.

### C.2 Testing different topics (task 13)

`assignment/part_c_llm_rag.py` asks six questions about different topics: hours, drink prices, vegan food, working, location, and history. It logs each stage, and the results are in `outputs/part_c_results.md`. For the video you can also use the interactive client, `python -m client.main`, and type questions live.

### C.3 Questions not in the documents (task 15)

Two unanswerable questions are tested: a kids' birthday party package, and the capital of France. Each answer is compared under two setups:

1. **The starter's prompt**: "Answer the question using only the reference material below."
2. **Safeguards:**
   * **Prompt-level:** `GROUNDED_PROMPT` gives an explicit rule. If the answer isn't clearly in the reference, reply exactly "Sorry, that information is not in the café documents." It also says not to use outside knowledge and to cite the source file.
   * **Application-level:** a **distance threshold**. Vector search *always* returns something, even for nonsense. Measured on-topic questions scored 0.09–0.22, so if the closest section is further than 0.23 the app refuses without asking the LLM at all.

Important finding to discuss: the threshold only catches *clearly off-topic* questions. "Capital of France" scored 0.261 and was blocked. "Birthday package" scored 0.189, as close as real questions, because it is café-ish. So the prompt rule is still needed. That's why real systems layer several safeguards.

### C.4 What actually happened (be honest about this in the report)

With `qwen3:1.7b`, the full log is in `outputs/part_c_results.md`:

* **Correct:** latte $4.20, directions from the station, and why it is called The Wandering Kettle.
* **Wrong:** "Is there anything vegan?" The model quoted the vegan list and then said "No, there is nothing vegan".
* **Wrong:** "Laptop on Friday evening?" It said "Yes", while quoting the rule that laptops go away after 6pm.
* **Unanswerable questions:** both the starter prompt and the grounded prompt refused correctly. No fabrication.

Why the wrong answers? In those cases the model chose the whole-file `search` tool and got about 7,500 characters of mixed context. `assignment/part_c_context_compare.py` re-asks the same questions with section context of about 1,200 characters. The **vegan answer became correct** and answers came 4–5× faster. The laptop answer stayed contradictory, so that one is the small model's reasoning, not retrieval. This connects Part A's improvement to real answer quality, which is a great point for the video.

---

## PART D — The iterative ReAct agent

File: `src/agent/react_agent.py`. Read it top to bottom. It is written to be read.

### D.1 One-shot vs ReAct

| One-shot (Part C) | ReAct loop (Part D) |
|---|---|
| The LLM chooses **one** tool, once. | The LLM chooses actions **repeatedly**. |
| The app always calls the LLM a second time to write the answer. | The LLM itself decides when it has enough and stops. |
| The tool result is pasted into a new prompt. | The tool result goes back into the **conversation history** as a `role: "tool"` message. |
| It can't handle "seating **and** food **and** allergies" well. | It can split the request and look each part up. |

**ReAct = Reason + Act.** Each iteration has three phases. Point at them in the code:

* **Reason / decision:** `response = llm(messages, ollama_tools)` inside `run_agent()`. The model "thinks" (qwen3's `thinking` text, printed as `THOUGHT`) and returns either `tool_calls` or a final answer.
* **Action:** `execute_tool(...)` → `session.call_tool(name, args)`. **The application** executes it over MCP, never the LLM.
* **Observation:** `messages.append({"role": "tool", "tool_name": name, "content": event.observation})`. The result is added to the history, so the next decision can use it.

### D.2 The loop, mapped to the assignment's pseudocode

```python
for number in range(1, max_steps + 1):              # while steps < MAX_STEPS
    response = llm(messages, ollama_tools)          #   decision = ask_llm(messages, tools)
    if not message.tool_calls:                      #   if decision is final_answer:
        return AgentResult(..., answer, ...)        #       return decision
    messages.append(<assistant tool_call message>)  #   messages += [tool_call
    for call in tool_calls:
        event = await execute_tool(...)             #   result = execute_selected_mcp_tool(decision)
        messages.append(<tool result message>)      #   , tool_result]
return AgentResult(..., SAFE_STOP_MESSAGE, ...)     # return safe_stop_message
```

### D.3 Every requirement and where it is implemented

| Requirement | Where |
|---|---|
| 16. Hand-written loop, no framework | `run_agent()`, a plain `for` loop. Only `ollama` and `mcp` libraries are used. |
| 17. The LLM chooses an action; the app executes it | The LLM returns `tool_calls`. `execute_tool()` makes the MCP call. |
| 18. Results go back; multiple dependent calls are possible | `role: "tool"` messages, and the loop continues until there are no tool calls. |
| 19. History | The `messages` list grows every iteration and is sent in full each time. |
| 19. Max iterations | `MAX_STEPS = 6` (env `AGENT_MAX_STEPS`). On reaching it, the agent returns `SAFE_STOP_MESSAGE` instead of guessing. |
| 19. Invalid tool name | `execute_tool()` returns `"ERROR: there is no tool named 'x'. Available tools: ..."` as an observation, so the model can correct itself. |
| 19. Malformed arguments | `validate_arguments()` checks against the MCP `inputSchema`: the arguments must be valid JSON and an object, with no unknown keys, all required keys present, and correct types. It safely repairs `"3"` → `3`. |
| 19. Tool errors | Exceptions from `call_tool` and `isError: true` results become `ERROR ...` observations, not crashes. |
| 20. Grounded final answer | `SYSTEM_PROMPT` asks for a source citation per fact and separate "Confirmed" and "Not stated in the documents" sections, with no invented details. |
| 20. Citation check | `check_citations()` compares every `(file / SECTION)` in the final answer with what tools actually returned. An invented citation, or facts with no citation, gets the answer **sent back** with the exact problems, up to 2 times. |
| 20. Evidence-only fallback | If the model still can't produce a grounded answer, `evidence_only_answer()` makes **the app** answer by quoting the retrieved sections verbatim with sources. Nothing in it can be invented. |
| Extra: LLM errors | If Ollama is down or the model is missing, the agent makes a safe stop instead of crashing. |
| Extra: tool curation | `curate_tools()` hides the whole-file `search` tool and the `source` argument from the LLM. The MCP server still has both. The small model kept misusing them: `source="faq.txt"` for opening hours filtered the answer *out*. Arguments are validated against the same curated schema. |
| Extra: no-evidence guard | If the model tries to answer before using any tool, it is nudged once to look things up first. |
| Extra: duplicate calls | The same tool with the same arguments is not run again. The model is told it already has that result. |
| Extra: context growth | Each observation is cut to 1,800 characters. |

All of these safeguards are tested **without an LLM** in `tests/test_agent.py`. A scripted fake LLM and a fake MCP session make each failure happen on purpose. This is good evidence for the 35-mark rubric row.

### D.4 Running it

```powershell
.venv\Scripts\python.exe -m agent.react_agent            # the challenge request
.venv\Scripts\python.exe -m agent.react_agent --demo     # 3 demo cases
```

Each iteration prints `THOUGHT`, `ACTION` (tool and arguments), `RESULT` (the observation), and `NEXT`. The full trace is saved to `traces/agent_<timestamp>.json`. For the report you need at least three iterations of the challenge request, showing the selected tool, arguments, result, and next decision. They are in the trace file and summarized in the report.

What a good final answer for the challenge looks like:

* **Confirmed:** dogs may sit on the small terrace, but not inside. Assistance animals are welcome anywhere (faq.txt / ANIMALS). Food options include plates, sandwiches, and pastries (menu_food.txt). Allergy notes cover nuts, wheat, dairy, and eggs, and the kitchen can't guarantee "free from" (allergens.txt).
* **Not stated:** **cats are never mentioned.** The documents only mention dogs and assistance animals, so the agent must *not* say "cats are welcome". This is exactly what requirement 20 is testing.

The small local models do **not** reach this ideal every time. D.5 shows what they actually produced. Comparing the real answer with this ideal one is a strong thing to do in the video.

### D.5 How the agent was debugged (a good story for the video)

The first version of the agent had a correct loop but a bad answer. This is what happened and what was changed:

1. **First run with `qwen3:1.7b`.** The model used `source` as a *topic* ("staff handbook", "menu section") instead of a file name. Two searches errored, it stopped after one useless search, and it invented citations such as "faq.txt / MENU FOOD?".
2. **Fix 1, citation check plus system prompt.** The citation check caught the invented sources and sent the answer back. But the 1.7B model ignored the feedback twice and kept inventing "cats are welcome outside".
3. **Fix 2, tool design.** `search_sections` now *tolerates* a bad `source`. `resolve_source()` maps "staff handbook" to `staff_handbook.txt`. Anything unknown makes the tool search all files and add a NOTE, instead of failing. An error wastes a whole agent step, which matters with small models. Real errors such as `top_k=50` still return `isError`.
4. **Fix 3, evidence-only fallback**, so an ungrounded answer can never be returned.
5. **Fix 4, tool curation and better feedback.** In the demo, the 1.7B model searched opening hours with `source="faq.txt"`, which hid `hours_access.txt`. It also kept leaving out citations. So the agent stopped offering `source` and the whole-file `search` to the LLM. The rejection message now lists the exact citations the model may use, for example `(hours_access.txt / WHEN WE ARE OPEN)`.
6. **Final run with `qwen3:1.7b`.** The output is in `outputs/part_d_agent_demo.txt`.
   * **Iteration 1:** three searches, each with a guessed `source` such as "seating.txt". All three were rejected as `invalid_arguments`, with the allowed keys listed.
   * **Iteration 2:** the model **corrected itself** and repeated the searches without `source`. This is the loop's error handling working as intended.
   * **Iteration 3:** the answer was rejected for having no citations.
   * **Iteration 4:** the answer was verified and the agent stopped.
   * **Result:** food and nut-allergy facts are correct and cited. But the seating search with `top_k=1` returned POWER OUTLETS, and the model then wrongly *stated* "the café does not have outdoor seating".
   * **Friday question:** answered 22:00, citing `hours_access.txt / WHEN WE ARE OPEN`, after an invented "faq.txt / HOUR_ACCESS" citation was rejected.
7. **`qwen3:4b`** searches one topic per iteration, a truly sequential ReAct pattern. Its results are in `outputs/part_d_challenge_qwen3-4b.txt`. In an earlier run it searched "outdoor seating", got CHILDREN instead of the terrace, and also said outdoor seating is "not stated". Each step takes 7–19 minutes on this CPU.

**The limitation to describe in the video** is *incorrect stopping caused by a retrieval vocabulary gap*. The documents say "terrace", while people say "outside" or "outdoor". When one search misses, the model treats "not found" as "doesn't exist" and stops. The report's limitation paragraph describes three fixes: a sub-question coverage check, a mandatory second differently-worded search before saying "not stated", and hybrid or synonym-boosted retrieval.

8. **A bug in my own safeguard.** `qwen3:4b` wrote two citations in one bracket: "(menu_food.txt / ALL DAY PLATES, menu_food.txt / SANDWICHES)". The first citation pattern read everything after the first "/" as one section name, so a *correct* answer was rejected. `find_citations()` now splits a bracket at commas, semicolons, and "and". `test_find_citations_handles_several_in_one_bracket` makes sure this stays fixed. Safeguards need tests too. A false rejection costs a whole extra LLM call, which is several minutes with the 4b model.

Lesson: **put guarantees in code, not in prompts.** Prompts make good behaviour more likely, and code checks make bad behaviour impossible.

### D.6 A limitation, and how to address it

See the "Limitation" paragraph in the report. The usual ones with a 1.7B local model are:

* **Unreliable tool selection or query wording.** For example, it searches "cat" and gets weak matches. Fixes: a bigger model (`OLLAMA_MODEL=qwen3:4b`), fewer and clearer tools, or a planning step that writes the list of sub-questions first.
* **Context growth.** Every observation is re-sent each iteration. Fixes: truncation (already done), summarizing old observations, or returning only short sections (already done thanks to Part A).
* **Stopping too early.** It answers after seating and food but forgets allergies. Fix: a checklist critic. Before accepting a final answer, ask the LLM, or check in code, whether every part of the question is covered, and continue if not.

---

## What to show in the video (checklist)

1. **A:** run `01_chromadb.py`, then `part_a_retrieval_eval.py`. Explain load → embed → store → search, top-K, the pet/toddler keyword example, and the before/after chunking table.
2. **B:** run `02_mcp_raw.py` and point at initialize, the notification, tools/list, and tools/call. Run `03_mcp_sdk.py`. Run `part_b_mcp_trace.py` and walk through request id 3 and its response. Then say the "plug, not the appliance" explanation.
3. **C:** run `python -m client.main` and ask 5 questions on different topics. Ask "Do you offer a birthday party package?" and discuss the safeguard.
4. **D:** run `python -m agent.react_agent --demo`. Show the multi-tool challenge (3+ iterations), the single-tool question that stops quickly, and the unanswerable one. Open the code and point at Reason, Act, and Observe. State the limitation.
5. Show `pytest` passing.
