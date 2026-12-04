"""
Tests for the Part D ReAct agent

The LLM and the MCP session are replaced with small fakes, so these run
without Ollama. Each test scripts what the "LLM" decides at every iteration
and checks what the loop does with it.
"""

from types import SimpleNamespace

from agent.react_agent import SAFE_STOP_MESSAGE, run_agent, validate_arguments

# The same input schemas the real MCP server reports for these two tools.
SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "top_k": {"type": "integer", "default": 3},
        "source": {"type": "string", "default": ""},
    },
    "required": ["query"],
}
GET_SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}

TOOLS = [
    SimpleNamespace(name="search_sections", description="search", input_schema=SEARCH_SCHEMA),
    SimpleNamespace(name="get_document", description="get", input_schema=GET_SCHEMA),
]


def tool_call(name, arguments):
    """What the LLM returns when it wants a tool."""
    call = SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))
    return SimpleNamespace(message=SimpleNamespace(content="", thinking="need data", tool_calls=[call]))


def final(text):
    """What the LLM returns when it answers."""
    return SimpleNamespace(message=SimpleNamespace(content=text, thinking="done", tool_calls=None))


def scripted_llm(*responses):
    """An LLM that gives these responses in order, and records what it was sent."""
    queue = list(responses)
    seen_messages = []

    def llm(messages, tools):
        seen_messages.append([dict(m) for m in messages])
        return queue.pop(0)

    llm.seen = seen_messages
    return llm


class FakeSession:
    """Stands in for the MCP ClientSession. Records every tools/call."""

    def __init__(self, error_for=None):
        self.calls = []
        self.error_for = error_for

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        text = f"result of {name} {arguments}"
        return SimpleNamespace(
            content=[SimpleNamespace(text=text)],
            is_error=(name == self.error_for),
        )


async def test_multiple_tool_calls_then_final_answer():
    """Two complementary tool calls, then the LLM stops and answers."""
    llm = scripted_llm(
        tool_call("search_sections", {"query": "outdoor seating"}),
        tool_call("search_sections", {"query": "food menu"}),
        final("Confirmed: ..."),
    )
    session = FakeSession()

    result = await run_agent("q", session, TOOLS, llm=llm, verbose=False)

    assert result.stopped_because == "final_answer"
    assert result.answer == "Confirmed: ..."
    assert [c[0] for c in session.calls] == ["search_sections", "search_sections"]
    # The application, not the LLM, ran the tools, and the results were sent
    # back: the 3rd LLM call saw both tool results in its history.
    roles = [m["role"] for m in llm.seen[2]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]


async def test_invalid_tool_name_is_reported_back():
    llm = scripted_llm(
        tool_call("search_the_web", {"query": "cats"}),
        tool_call("search_sections", {"query": "cats"}),
        final("answer"),
    )
    session = FakeSession()

    result = await run_agent("q", session, TOOLS, llm=llm, verbose=False)

    first = result.steps[0].events[0]
    assert first.status == "invalid_tool"
    assert "Available tools" in first.observation
    # The bad name never reached the MCP server
    assert session.calls == [("search_sections", {"query": "cats"})]


async def test_malformed_arguments_are_rejected():
    llm = scripted_llm(
        tool_call("search_sections", "{not json"),
        tool_call("search_sections", {"top_k": 2}),          # missing query
        tool_call("search_sections", {"query": "x", "colour": "red"}),  # unknown key
        final("answer"),
    )
    session = FakeSession()

    result = await run_agent("q", session, TOOLS, llm=llm, verbose=False)

    statuses = [s.events[0].status for s in result.steps if s.events]
    assert statuses == ["invalid_arguments"] * 3
    assert session.calls == []


async def test_tool_error_is_an_observation_not_a_crash():
    llm = scripted_llm(
        tool_call("get_document", {"name": "nope.txt"}),
        final("answer"),
    )
    result = await run_agent("q", FakeSession(error_for="get_document"), TOOLS, llm=llm, verbose=False)

    assert result.steps[0].events[0].status == "tool_error"
    assert result.stopped_because == "final_answer"


async def test_max_steps_gives_a_safe_stop():
    llm = scripted_llm(*[tool_call("search_sections", {"query": f"q{i}"}) for i in range(3)])

    result = await run_agent("q", FakeSession(), TOOLS, llm=llm, max_steps=3, verbose=False)

    assert result.stopped_because == "max_steps"
    assert result.answer == SAFE_STOP_MESSAGE


async def test_duplicate_call_is_not_run_twice():
    llm = scripted_llm(
        tool_call("search_sections", {"query": "nuts"}),
        tool_call("search_sections", {"query": "nuts"}),
        final("answer"),
    )
    session = FakeSession()

    result = await run_agent("q", session, TOOLS, llm=llm, verbose=False)

    assert len(session.calls) == 1
    assert result.steps[1].events[0].status == "duplicate"


async def test_answer_without_evidence_is_nudged_once():
    llm = scripted_llm(
        final("Sure, cats are welcome!"),             # made up, no tool used
        tool_call("search_sections", {"query": "animals"}),
        final("grounded answer"),
    )
    result = await run_agent("q", FakeSession(), TOOLS, llm=llm, verbose=False)

    assert result.steps[0].decision == "nudged"
    assert result.answer == "grounded answer"


def test_validate_arguments_repairs_numeric_strings():
    args, error = validate_arguments(SEARCH_SCHEMA, {"query": "nuts", "top_k": "2"})
    assert error is None
    assert args == {"query": "nuts", "top_k": 2}


def test_validate_arguments_rejects_wrong_type():
    args, error = validate_arguments(SEARCH_SCHEMA, {"query": 42})
    assert args is None
    assert "must be string" in error


# --- grounding check (requirement 20: no invented sources) -------------------

from agent.react_agent import check_citations, Step, ToolEvent  # noqa: E402

EVIDENCE = [Step(1, "", "tool_call", [ToolEvent(
    "search_sections", {"query": "dogs"}, "ok",
    "[1] source: faq.txt | section: ANIMALS (distance: 0.180)\nDogs are welcome on the terrace.",
)])]


def test_check_citations_accepts_retrieved_section():
    answer = "Confirmed from the café documents:\n- Dogs may sit on the terrace (faq.txt / ANIMALS)"
    assert check_citations(answer, EVIDENCE) == []


def test_check_citations_rejects_invented_section_and_file():
    answer = ("Confirmed from the café documents:\n- Cats welcome (faq.txt / CATS)\n"
              "- Vegan cake (menu_food.txt / CAKES)")
    problems = check_citations(answer, EVIDENCE)
    assert len(problems) == 2


def test_check_citations_rejects_uncited_facts():
    answer = "Confirmed from the café documents:\n- Dogs may sit on the terrace"
    assert check_citations(answer, EVIDENCE)


class EvidenceSession(FakeSession):
    """Returns a real-looking search_sections result."""

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return SimpleNamespace(content=[SimpleNamespace(text=EVIDENCE[0].events[0].observation)],
                               is_error=False)


async def test_ungrounded_final_answer_is_sent_back():
    llm = scripted_llm(
        tool_call("search_sections", {"query": "animals"}),
        final("Confirmed from the café documents:\n- Cats welcome (faq.txt / CATS)"),
        final("Confirmed from the café documents:\n- Dogs on the terrace (faq.txt / ANIMALS)\n"
              "Not stated in the documents:\n- cats"),
    )
    result = await run_agent("q", EvidenceSession(), TOOLS, llm=llm, verbose=False)

    assert result.steps[1].decision == "rejected_ungrounded"
    assert result.stopped_because == "final_answer"
    assert "ANIMALS" in result.answer


async def test_persistently_ungrounded_answer_falls_back_to_evidence():
    bad = final("Confirmed from the café documents:\n- Cats welcome (faq.txt / CATS)")
    llm = scripted_llm(tool_call("search_sections", {"query": "animals"}), bad, bad, bad)

    result = await run_agent("q", EvidenceSession(), TOOLS, llm=llm, verbose=False)

    assert result.stopped_because == "evidence_only"
    assert "(faq.txt / ANIMALS) Dogs are welcome on the terrace." in result.answer
    assert "Cats welcome" not in result.answer


def test_curate_tools_hides_whole_file_search_and_source():
    from agent.react_agent import curate_tools

    tools = TOOLS + [SimpleNamespace(name="search", description="whole files", input_schema=GET_SCHEMA)]
    offered = {t.name: t for t in curate_tools(tools)}

    assert "search" not in offered
    assert "source" not in offered["search_sections"].input_schema["properties"]
    # The original MCP schema is untouched
    assert "source" in SEARCH_SCHEMA["properties"]


async def test_hidden_argument_is_rejected_as_unknown():
    llm = scripted_llm(
        tool_call("search_sections", {"query": "hours", "source": "faq.txt"}),
        final("answer"),
    )
    session = FakeSession()
    result = await run_agent("q", session, TOOLS, llm=llm, verbose=False)

    assert result.steps[0].events[0].status == "invalid_arguments"
    assert session.calls == []


def test_find_citations_handles_several_in_one_bracket():
    from agent.react_agent import find_citations

    text = ("Eggs $6.20 (menu_food.txt / ALL DAY PLATES, menu_food.txt / SANDWICHES). "
            "Closes 22:00 (as stated in hours_access.txt). Dogs (faq.txt / ANIMALS)")
    assert find_citations(text) == [
        ("menu_food.txt", "ALL DAY PLATES"),
        ("menu_food.txt", "SANDWICHES"),
        ("hours_access.txt", ""),
        ("faq.txt", "ANIMALS"),
    ]
