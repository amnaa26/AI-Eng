"""
Part B: trace MCP tool calls from client to server and back

    uv run python assignment/part_b_mcp_trace.py

Builds on steps/02_mcp_raw.py: talks raw JSON-RPC over stdio, but this time
  - calls the new search_sections tool and list_documents,
  - triggers a tool error on purpose (top_k out of range) to show isError,
  - sends an unknown method to show a protocol-level JSON-RPC error,
and saves a sanitized copy of every message to outputs/part_b_mcp_trace.json.

"Sanitized" = long texts are shortened and nothing machine-specific (paths,
user names, environment) is recorded.
"""

import json
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).parent.parent / "outputs" / "part_b_mcp_trace.json"
trace: list[dict] = []


def sanitize(obj, limit: int = 300):
    """Shorten long strings so the trace stays readable in a report."""
    if isinstance(obj, str):
        return obj if len(obj) <= limit else obj[:limit] + f"... [{len(obj)} chars total]"
    if isinstance(obj, dict):
        return {k: sanitize(v, limit) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v, limit) for v in obj]
    return obj


def send(proc, message: dict, label: str) -> None:
    proc.stdin.write(json.dumps(message) + "\n")
    proc.stdin.flush()
    trace.append({"step": label, "direction": "client -> server", "message": sanitize(message)})
    print(f"\n>>> {label}\n{json.dumps(sanitize(message), indent=2, ensure_ascii=False)}")


def receive(proc, label: str) -> dict:
    line = proc.stdout.readline()
    message = json.loads(line)
    trace.append({"step": label, "direction": "server -> client", "message": sanitize(message)})
    print(f"\n<<< {label}\n{json.dumps(sanitize(message), indent=2, ensure_ascii=False)}")
    return message


def main() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "server.main"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8",
    )
    try:
        # 1. Handshake: initialize request + response, then the notification
        send(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "part-b-tracer", "version": "1.0"}}}, "initialize")
        receive(proc, "initialize result")
        send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"},
             "notifications/initialized (no id, no reply)")

        # 2. Discovery: which tools exist and what arguments they take
        send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, "tools/list")
        tools = receive(proc, "tools/list result")["result"]["tools"]
        print("\n--- tools discovered ---")
        for t in tools:
            print(f"  {t['name']}: args={list(t['inputSchema']['properties'])} "
                  f"required={t['inputSchema'].get('required', [])}")

        # 3. Invocation: one successful tools/call (the traced example)
        send(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "search_sections",
            "arguments": {"query": "can I sit outside with an animal", "top_k": 2}}},
             "tools/call search_sections")
        receive(proc, "tools/call search_sections result")

        # 4. A second tool, with no arguments at all
        send(proc, {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "list_documents", "arguments": {}}}, "tools/call list_documents")
        receive(proc, "tools/call list_documents result")

        # 5. Tool-level error: the call is valid JSON-RPC, but the tool fails.
        #    The answer is still a 'result', flagged with isError: true.
        send(proc, {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "search_sections",
            "arguments": {"query": "milk", "top_k": 50}}},
             "tools/call with a bad argument")
        receive(proc, "tool error result (isError)")

        # 6. Protocol-level error: a method the server does not know.
        #    The answer is a JSON-RPC 'error' object instead of a 'result'.
        send(proc, {"jsonrpc": "2.0", "id": 6, "method": "tools/explode"}, "unknown method")
        receive(proc, "JSON-RPC error")
    finally:
        proc.stdin.close()
        proc.wait(timeout=15)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsanitized trace written to {OUT}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
