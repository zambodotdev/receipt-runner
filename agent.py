#!/usr/bin/env python3
"""
ReceiptRunner: a small research-and-verify agent that works against the live
Zambo MCP server, traced end to end with Sentry Agent Tracing.

The agent runs a local open-weight model (Qwen 2.5 1.5B via Ollama) in a
tool-choice loop over three real tools on https://zambo.dev/mcp :

  - capability_search  (free discovery: which tool does X, or check a receipt)
  - live_price         (real work: live crypto price, returns a public receipt)
  - (the model picks; every executed work call returns a Zambo receipt URL)

Two loop implementations live here:

  --mode v1  the original loop. The full raw text of every tool result is
             appended to the conversation and resent to the model on every
             turn. No duplicate-call guard.
  --mode v2  the second loop. Tool results are digested before they enter
             the conversation (top matches only, structured result fields),
             and an identical repeat call is refused by the harness.
  --mode v3  v2 plus a receipt gate on the final answer: the harness
             rejects any summary whose figures appear in no tool result
             from the run, and requires the receipt check to have happened.
             Two turns before the budget ends the harness also forces a
             wrap-up: finish from the record, state refusals as refusals.

Everything the agent does is real: real model calls (token counts come from
Ollama's own response), real MCP tool calls, real receipts. Sentry spans use
the documented gen_ai conventions (gen_ai.invoke_agent / gen_ai.chat /
gen_ai.execute_tool with gen_ai.usage.* token attributes).

Usage:
  SENTRY_DSN=<dsn> python agent.py --mode v1 --out run-v1.json
  SENTRY_DSN=<dsn> python agent.py --mode v2 --out run-v2.json
"""

import argparse
import json
import os
import re
import sys
import time
import uuid

import requests
import sentry_sdk

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("AGENT_MODEL", "qwen2.5:1.5b")
MCP_URL = "https://zambo.dev/mcp?full=true"
MAX_TURNS = 16

SYSTEM_PROMPT = """You are ReceiptRunner, a research agent. You work by calling tools on a remote MCP server, one step at a time.

Available tools:
1. capability_search  arguments: {"q": "<phrase>"}  -- free. Finds which Zambo tool does something, or checks an existing receipt when q is a receipt link or id.
2. live_price  arguments: {"symbol": "<ticker>"}  -- live crypto price for one coin, e.g. BTC. Returns a receipt link for the lookup.

Reply with exactly one JSON object per turn and nothing else:
{"tool": "<tool name>", "arguments": {...}}  to call a tool
{"final": "<your finished summary>"}  when the task is fully done

Never invent a price or a receipt link. Only report values that a tool returned."""

TASK = """Task:
1. Use capability_search to find which tool gives a live crypto price.
2. Get the live price of BTC, then ETH, then SOL.
3. Take the receipt link from your first price lookup and check it with capability_search (put the receipt link in q).
4. Finish with a summary that lists every price a tool actually returned, the receipt link of the first lookup, and what the receipt check said."""


# ---------------------------------------------------------------- MCP client

class McpClient:
    def __init__(self):
        self.session = requests.Session()
        self._id = 0

    def call_tool(self, name, arguments):
        self._id += 1
        resp = self.session.post(
            MCP_URL,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            json={"jsonrpc": "2.0", "id": self._id, "method": "tools/call",
                  "params": {"name": name, "arguments": arguments}},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        result = data.get("result", {})
        text = ""
        if result.get("content"):
            text = result["content"][0].get("text", "")
        structured = result.get("structuredContent") or {}
        return {
            "text": text,
            "structured": structured,
            "is_error": bool(result.get("isError")),
        }


# ---------------------------------------------------------------- Ollama

def ollama_chat(messages):
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": MODEL, "messages": messages, "stream": False,
              "format": "json", "options": {"temperature": 0.2}},
        timeout=600,
    )
    resp.raise_for_status()
    data = resp.json()
    return {
        "content": data["message"]["content"],
        "input_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "model": data.get("model", MODEL),
    }


# ---------------------------------------------------------------- digests (v2)

def digest_result(tool, result):
    """v2: shrink a tool result before it enters the conversation."""
    structured = result.get("structured") or {}
    inner = structured.get("result")
    if isinstance(inner, dict) and inner.get("result"):
        out = inner["result"]
        if inner.get("receipt_url"):
            out += f"\nReceipt: {inner['receipt_url']}"
        return out
    if isinstance(inner, str) and inner:
        return inner
    text = result["text"]
    if tool == "capability_search":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        head = "\n".join(lines[:5])
        return f"{head}\n[{len(lines)} matches total, {len(text)} chars; top matches shown]"
    return text[:1200]


def build_ledger(tool_log):
    """The run ledger: the facts the record supports, extracted from the
    executed tool results themselves. The harness hands this to the model
    when it forces a wrap-up, and the gate checks finals against it."""
    lines = []
    for entry in tool_log:
        text = entry.get("result_text") or ""
        first = text.splitlines()[0] if text.splitlines() else ""
        if entry["tool"] == "live_price" and not entry.get("is_error"):
            lines.append(f"- {first} | receipt in result")
        elif entry["tool"] == "live_price" and entry.get("is_error"):
            sym = entry["arguments"].get("symbol", "?")
            lines.append(f"- {sym} lookup: REFUSED by the server, no price returned")
        elif entry["tool"] == "capability_search" and "match" in text:
            lines.append(f"- receipt check: {first}")
    return "\n".join(lines) if lines else "(no completed lookups yet)"


def gate_final(final_text, executed_texts, tool_log):
    """v3: the harness checks the agent's summary against the record of
    what its tools actually returned. A figure that appears in no tool
    result is rejected, and the receipt check must have happened."""
    joined = "\n".join(executed_texts)
    figures = re.findall(r"\$[0-9][0-9,]*\.[0-9]{2}", final_text)
    invented = [f for f in figures if f not in joined]
    if invented:
        return ("REJECTED by the receipt gate: these figures appear in no "
                f"tool result from this run: {', '.join(invented)}. Only "
                "report values a tool actually returned. If a lookup was "
                "refused, say so instead of inventing a value.")
    checked = any(
        entry["tool"] == "capability_search"
        and "zambo.dev/run/" in json.dumps(entry["arguments"])
        for entry in tool_log
    )
    if not checked:
        return ("REJECTED by the receipt gate: you have not checked the "
                "receipt yet. Call capability_search with the receipt link "
                "from your first price lookup in q, then finish.")
    return None


# ---------------------------------------------------------------- agent loop

def run_agent(mode, out_path):
    dsn = os.environ.get("SENTRY_DSN", "")
    sentry_sdk.init(dsn=dsn or None, traces_sample_rate=1.0,
                    environment=f"agent-{mode}")
    conversation_id = str(uuid.uuid4())
    mcp = McpClient()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TASK},
    ]
    stats = {
        "mode": mode, "model": MODEL, "conversation_id": conversation_id,
        "turns": 0, "chat_calls": 0, "input_tokens": 0, "output_tokens": 0,
        "tool_calls_executed": 0, "tool_calls_blocked_duplicate": 0,
        "parse_errors": 0, "finals_rejected": 0, "receipts": [], "tool_log": [],
        "chat_log": [],
        "final": None, "wall_seconds": None,
    }
    seen_calls = set()
    executed_texts = []
    started = time.time()

    with sentry_sdk.start_span(
        name="invoke_agent ReceiptRunner",
        attributes={"sentry.op": "gen_ai.invoke_agent"},
    ) as txn:
        txn.set_attribute("gen_ai.operation.name", "invoke_agent")
        txn.set_attribute("gen_ai.agent.name", "ReceiptRunner")
        txn.set_attribute("gen_ai.provider.name", "ollama")
        txn.set_attribute("gen_ai.request.model", MODEL)
        txn.set_attribute("gen_ai.conversation.id", conversation_id)
        txn.set_attribute("agent.mode", mode)

        for turn in range(1, MAX_TURNS + 1):
            stats["turns"] = turn
            if mode == "v3" and turn == MAX_TURNS - 2:
                messages.append({"role": "user", "content":
                    "Budget nearly exhausted. Finish now with a final "
                    "summary. Do not call any more tools. The run ledger "
                    "below is extracted from your tool results; report "
                    "exactly these facts and nothing else:\n"
                    + build_ledger(stats["tool_log"])})
            with sentry_sdk.start_span(
                    name=f"chat {MODEL}",
                    attributes={"sentry.op": "gen_ai.chat"}) as span:
                span.set_attribute("gen_ai.operation.name", "chat")
                span.set_attribute("gen_ai.provider.name", "ollama")
                span.set_attribute("gen_ai.request.model", MODEL)
                span.set_attribute("gen_ai.agent.name", "ReceiptRunner")
                span.set_attribute("gen_ai.conversation.id", conversation_id)
                span.set_attribute("gen_ai.input.messages",
                                   json.dumps(messages)[-4000:])
                reply = ollama_chat(messages)
                span.set_attribute("gen_ai.usage.input_tokens", reply["input_tokens"])
                span.set_attribute("gen_ai.usage.output_tokens", reply["output_tokens"])
                span.set_attribute("gen_ai.usage.total_tokens",
                                   reply["input_tokens"] + reply["output_tokens"])
                span.set_attribute("gen_ai.response.model", reply["model"])
                span.set_attribute("gen_ai.output.messages",
                                   json.dumps([{"role": "assistant",
                                                "content": reply["content"]}]))
            stats["chat_calls"] += 1
            stats["chat_log"].append({"turn": turn,
                                      "input_tokens": reply["input_tokens"],
                                      "output_tokens": reply["output_tokens"]})
            stats["input_tokens"] += reply["input_tokens"]
            stats["output_tokens"] += reply["output_tokens"]
            messages.append({"role": "assistant", "content": reply["content"]})

            try:
                action = json.loads(reply["content"])
            except (json.JSONDecodeError, TypeError):
                stats["parse_errors"] += 1
                messages.append({"role": "user",
                                 "content": "That reply was not valid JSON. Reply with exactly one JSON object."})
                continue

            if "final" in action:
                if mode == "v3":
                    rejection = gate_final(action["final"], executed_texts,
                                           stats["tool_log"])
                    if rejection is not None:
                        stats["finals_rejected"] += 1
                        messages.append({"role": "user", "content":
                            rejection + "\nRun ledger (report exactly "
                            "these facts):\n"
                            + build_ledger(stats["tool_log"])})
                        continue
                stats["final"] = action["final"]
                break

            tool = action.get("tool")
            arguments = action.get("arguments") or {}
            if tool not in ("capability_search", "live_price"):
                messages.append({"role": "user",
                                 "content": f"Unknown tool {tool!r}. Use capability_search or live_price."})
                continue

            call_key = (tool, json.dumps(arguments, sort_keys=True))
            if mode in ("v2", "v3") and call_key in seen_calls:
                stats["tool_calls_blocked_duplicate"] += 1
                stats["tool_log"].append({"tool": tool, "arguments": arguments,
                                          "blocked_duplicate": True})
                messages.append({"role": "user",
                                 "content": f"You already called {tool} with those exact arguments and got the result above. Do not repeat it; move to the next step."})
                continue
            seen_calls.add(call_key)

            with sentry_sdk.start_span(
                    name=f"execute_tool {tool}",
                    attributes={"sentry.op": "gen_ai.execute_tool"}) as span:
                span.set_attribute("gen_ai.operation.name", "execute_tool")
                span.set_attribute("gen_ai.tool.name", tool)
                span.set_attribute("gen_ai.agent.name", "ReceiptRunner")
                span.set_attribute("gen_ai.conversation.id", conversation_id)
                span.set_attribute("gen_ai.tool.call.arguments", json.dumps(arguments))
                try:
                    result = mcp.call_tool(tool, arguments)
                    errored = result["is_error"]
                except Exception as exc:  # real failure surface, kept in the trace
                    result = {"text": f"TOOL TRANSPORT ERROR: {exc}", "structured": {},
                              "is_error": True}
                    errored = True
                span.set_attribute("tool.result.chars", len(result["text"]))
                receipt_match = re.search(r"https://zambo\.dev/run/[0-9a-f-]{36}",
                                          result["text"])
                if receipt_match:
                    span.set_attribute("tool.receipt_url", receipt_match.group(0))
                if errored:
                    try:
                        span.status = "error"
                    except Exception:
                        pass
                    span.set_attribute("error.type", "ToolError")
            stats["tool_calls_executed"] += 1
            if receipt_match and receipt_match.group(0) not in stats["receipts"]:
                stats["receipts"].append(receipt_match.group(0))
            stats["tool_log"].append({"tool": tool, "arguments": arguments,
                                      "result_chars": len(result["text"]),
                                      "result_text": result["text"],
                                      "is_error": errored})
            executed_texts.append(result["text"])
            if mode == "v1":
                fed_back = result["text"]
            else:
                fed_back = digest_result(tool, result)
            messages.append({"role": "user",
                             "content": f"Tool result from {tool}:\n{fed_back}"})
        else:
            stats["final"] = None

    stats["wall_seconds"] = round(time.time() - started, 2)
    sentry_sdk.flush(timeout=10)
    with open(out_path, "w") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["v1", "v2", "v3"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run_agent(args.mode, args.out)


if __name__ == "__main__":
    main()
