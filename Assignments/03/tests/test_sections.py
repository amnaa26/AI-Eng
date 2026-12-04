"""
Tests for the Part A improvement: section chunking with metadata,
and the search_sections MCP tool that uses it.
"""

import pytest

from server.indexer import split_into_sections
from server.main import mcp

SAMPLE = """
The Wandering Kettle - Test File

ANIMALS

Dogs are welcome on the terrace.

PAYMENT

Cash and cards.
"""


def test_split_into_sections_keeps_title_heading_and_metadata():
    sections = split_into_sections("faq.txt", SAMPLE)

    assert [s["metadata"]["section"] for s in sections] == ["ANIMALS", "PAYMENT"]
    first = sections[0]
    assert first["id"] == "faq.txt#00-animals"
    assert first["metadata"]["source"] == "faq.txt"
    # Each chunk carries its title and heading so it makes sense alone
    assert first["text"].startswith("The Wandering Kettle - Test File\nANIMALS")
    assert "Cash" not in first["text"]


async def test_search_sections_returns_the_right_section():
    result = await mcp.call_tool("search_sections", {"query": "can I bring my dog", "top_k": 1})
    text = result.content[0].text

    assert "source: faq.txt | section: ANIMALS" in text
    # Only that section, not the whole FAQ
    assert "PAYMENT" not in text


async def test_search_sections_metadata_filter():
    result = await mcp.call_tool(
        "search_sections", {"query": "milk", "top_k": 3, "source": "allergens.txt"}
    )
    text = result.content[0].text

    assert text.count("source: allergens.txt") == 3


async def test_search_sections_unknown_source_falls_back_to_all_files():
    result = await mcp.call_tool("search_sections", {"query": "dogs", "source": "SEATING"})
    text = result.content[0].text

    assert text.startswith("NOTE: 'SEATING' is not a file name")
    assert "section: ANIMALS" in text


async def test_search_sections_bad_top_k_is_a_tool_error():
    # Called in-process the SDK raises ToolError. Over the wire (stdio) the same
    # error arrives as a tools/call result with isError=true (see Part B trace).
    with pytest.raises(Exception, match="top_k must be between 1 and 10"):
        await mcp.call_tool("search_sections", {"query": "milk", "top_k": 50})


def test_resolve_source_accepts_loose_names():
    from server.main import resolve_source
    known = ["allergens.txt", "faq.txt", "menu_drinks.txt", "menu_food.txt", "staff_handbook.txt"]

    assert resolve_source("faq.txt", known) == "faq.txt"
    assert resolve_source("staff handbook", known) == "staff_handbook.txt"
    assert resolve_source("Allergens", known) == "allergens.txt"
    assert resolve_source("menu", known) is None          # ambiguous: two menus
    assert resolve_source("secret_recipes.txt", known) is None
