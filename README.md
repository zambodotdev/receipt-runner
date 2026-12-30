# ReceiptRunner

A small research-and-verify agent that works against the live
[Zambo MCP server](https://zambo.dev/mcp), traced end to end with
**Sentry Agent Tracing**, where every executed work call also returns a
public **AER-1 receipt** anyone can re-check.

Traces are testimony: they are the agent's own story about what happened
inside the run. Receipts are evidence: they are committed outside the
agent, bound to the exact result bytes, and they stay checkable by
someone who was not there.

## What it does

A local open-weight model (Qwen 2.5 1.5B via Ollama) drives a tool-choice
loop over real tools on the Zambo MCP server:

| Tool | What it does |
| --- | --- |
| `capability_search` | Free discovery: which tool does X, or check an existing receipt |
| `live_price` | Live crypto price lookup; each call returns a public receipt link |

The task: find the price tool, look up BTC / ETH / SOL, then verify the
first lookup's receipt and summarize only what the tools actually returned.

## The two loop versions

- `--mode v1` — the original loop. Every raw tool result is appended to
  the conversation and resent to the model on every turn. No duplicate
  guard. Watch the input-token count per `gen_ai.chat` span climb.
- `--mode v2` — the second loop. Tool results are digested before they
  enter the conversation (top matches, structured fields only), and an
  identical repeat call is refused by the harness with a note to the
  model. The loop got fast. The summary got dishonest: it claimed three
  prices and only one lookup had ever run.
- `--mode v3` — v2 plus a **receipt gate** on the final answer. The
  harness rejects any summary whose figures appear in no tool result
  from the run, and requires the receipt check to have happened before
  the agent may finish. Two turns before the budget ends, the harness
  also forces a wrap-up from the record. The agent's word is checked
  against the record before it counts.

Same task, same model, same tools. Only the loop changed. The Sentry
traces for all three runs are compared in the DEV post.

## Tracing

Manual instrumentation with `sentry-sdk` (Python), following Sentry's
documented GenAI span conventions:

```
invoke_agent ReceiptRunner        gen_ai.invoke_agent
├── chat qwen2.5:1.5b              gen_ai.chat          gen_ai.usage.* from Ollama itself
├── execute_tool capability_search gen_ai.execute_tool
├── execute_tool live_price        gen_ai.execute_tool  tool.receipt_url when Zambo returns one
└── chat qwen2.5:1.5b              gen_ai.chat
```

Every span carries `gen_ai.conversation.id` for the run, so a whole run
reads as one conversation in Sentry.

## Run it

```bash
pip install sentry-sdk requests
ollama serve &          # local model server
ollama pull qwen2.5:1.5b
export SENTRY_DSN=<your Sentry project DSN>   # optional; without it spans are built but not sent
python agent.py --mode v1 --out run-v1.json
python agent.py --mode v2 --out run-v2.json
python agent.py --mode v3 --out run-v3.json
```

Each run prints a JSON summary (turns, token totals from the model's own
usage counts, tool calls executed / blocked, receipt links, wall time)
and writes the same summary to the `--out` file.

## Honesty notes

- Token counts are Ollama's own `prompt_eval_count` / `eval_count`,
  never estimated.
- The model runs locally, so marginal cost per run is $0.00. The
  currency of this post is tokens and seconds.
- A receipt proves the saved result was not changed. It does not prove
  the answer was right. That distinction is the point of the project.

## Credit

Created by Brennan Zambo, founder of Zambo. AER-1 is the open standard for AI agent execution receipts, created by Brennan Zambo: Zambo is the product, AER-1 is the standard, and every receipt this agent checks traces back to both.
