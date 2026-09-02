# Tool-conformance issue — Llama-3.2-1B-Instruct-F16

**Status: open. Not a migration regression — proven, not assumed.**

Three inherited cases from `AbstractBaseChatModelIT` fail on this fixture:

- `should_execute_a_tool_then_answer`
- `should_execute_a_tool_without_arguments_then_answer`
- `should_execute_multiple_tools_in_parallel_then_answer`

They fail identically through the synchronous and the streaming path.

## The controlled comparison

The pre-migration adapter (the commit before the façade migration) was run in a **separate clean
worktree** against the migrated adapter. Same GGUF, same temperature/top-p/seed/token budget, same
CUDA/TornadoVM tuple, **one method per JVM** so device memory could not accumulate, and the selector
verified in each log.

| Case | Legacy adapter | Migrated adapter |
| --- | --- | --- |
| `should_execute_a_tool_then_answer` | 1 call, `getWeather`, `{"city":"Munich"}`, ended on stop token — **fails** | 1 call, `getWeather`, `{"city": "Munich"}`, `TOOL_CALL` — **fails** |
| `should_execute_a_tool_without_arguments_then_answer` | args `{"type":"object","properties":{}}` — **the schema, echoed back as arguments** — **fails** | args `{"properties": "{}", "type": "object"}` — the same echo — **fails** |
| `should_execute_multiple_tools_in_parallel_then_answer` | **1** call, not 2; raw output 412 chars — **fails** | **1** call, not 2; raw output 412 chars, same prefix — **fails** |

**Both fail equivalently, so this is a fixture/model-conformance limitation.**

The parallel-tools case is the clearest: both adapters produced **the same 412-character response**
from the same prompt. Prompt encoding is equivalent; the model simply does not emit two calls.

The no-argument case is the same defect on both sides — a 1B model handed a tool whose schema is
`{"type":"object","properties":{}}` echoes that schema into the `arguments` field instead of `{}`.
The exact key order differs between runs, which is sampling, not a difference in what the adapter
sent.

One difference is an improvement rather than a regression: the migrated adapter reports the engine's
`TOOL_CALL` finish reason where the legacy one only knew it had hit a stop token.

## What was ruled out

- **Tool JSON serialization.** The engine's encoder was changed to match the adapters' previous
  serialization exactly — compact, empty description omitted — and the failures were unchanged.
- **Tool-call ids.** The façade requires a non-blank id where the internal type allowed none, but
  `LlamaChatFormat.encodeToolCallAssistantTurn` renders only the name and parameters, so the id never
  reaches the prompt.

## What is verified, and what is not

**Verified deterministically, without a model** — `GPULlama3ConversionsTest`, 20 cases: one call with
arguments; a no-argument call keeping `{}`; two ordered calls with distinct ids; every engine stop
reason mapped, with `TOOL_CALL` → `TOOL_EXECUTION` and a truncated call staying `LENGTH`; tool
results mapped back with matching ids and names; the synchronous and streaming paths deriving
identical requests from identical calls; a full call/result round trip keeping ids matched; and
tool-shaped text that produced no valid call staying ordinary text.

**Not verified:** that *this fixture* chooses to emit the calls those three inherited cases assert.
That is a property of a 1B model, and it was not true before the migration either.

## What must not be done about it

- The tests are **not** disabled to make the suite green.
- `supportsTools()` is **not** set to false: this integration genuinely supports tool calling, and
  the deterministic tests above are the evidence.
- The inherited suite is **not** described as passing.

A larger or more tool-conformant fixture is the way to close this, not a change to the adapter.
