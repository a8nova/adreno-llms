# Agent controls for the warm text engines

Background agents (Edgi's job-search agent) drive three engines in their warm, load-once mode and need three things
a chat UI does not: a **speed cap** so a long job does not heat the phone or starve the screen, a **GPU yield** so
the UI keeps drawing while the model runs, and **constrained decoding** so a reply is guaranteed to parse.

| engine | warm mode | `/rate` | `/yield` | `/grammar` |
|---|---|---|---|---|
| `bonsai-2-5-27b` | `--interactive` | yes | yes | yes |
| `lfm2-5-350m` | `--serve` (`GEN` requests) | no | no | yes |
| `functiongemma-270m-it` | `--serve` (new; alias `--interactive`) | no | no | yes |

The engine's existing protocol is unchanged: everything below is new commands on stdin and new lines on stderr.
A client that never sends them gets exactly the old behaviour (bonsai-2-5-27b's goldens are unchanged).

## Speed cap (bonsai-2-5-27b)

| | |
|---|---|
| `/rate <tok/s>` (stdin) | cap decode speed from now on; `0` = uncapped. Read by the stdin thread, so it applies **mid-reply** |
| `BONSAI_RATE=<tok/s>` or `NNOPT_RATE` (env) | the cap at start (default 0) |
| `BONSAI_RATE_WINDOW_MS` (env) | catch-up window, default 500 |
| stderr | `[rate] cap now N tok/s` on every `/rate` |

How it paces: token k of a reply is handed out no earlier than `t0 + k/N`. `t0` is pulled forward whenever the
schedule would trail the clock by more than the window, so over any `w` seconds at most `N·(w + 0.5) + 1` tokens
come out. An MTP verify pass that yields two tokens at once has them spaced `1/N` apart; a slow step (a context
rebuild) is caught up by at most half a second. The wait happens before a token is written, with the GPU idle.
The first token of a reply is never delayed (time to first token is unchanged). Stop (byte `0x18`) and `/rate`
end a wait at once. With the cap at 0 the cost is one relaxed atomic load per token.

## GPU yield (bonsai-2-5-27b)

| | |
|---|---|
| `/yield on\|off` (stdin) | live |
| `BONSAI_GPU_YIELD=1` (env) | on at start |
| `NNOPT_GPU_YIELD_LAYERS`, `NNOPT_GPU_YIELD_MS` (env) | every 4 layers, 4 ms idle (defaults) |

Every few layers the engine drains its queue and leaves the GPU idle for a few ms so the compositor can draw a
frame. It costs decode speed (measured below), so it is for background runs.

**Why not `NNOPT_GPU_YIELD`:** Edgi's `ProcessEngine.spawn()` sets `NNOPT_GPU_YIELD=1` for every engine it starts
(the small models implement a light yield of 2-3%). Bonsai 2.5's yield costs much more, so reading that variable
would slow every Bonsai chat the day Edgi picks up this engine. Bonsai 2.5 therefore ignores `NNOPT_GPU_YIELD`
(as it did before) and takes `BONSAI_GPU_YIELD=1` or `/yield on`.

## Constrained decoding (all three)

```
/grammar choices ["apply","skip","maybe"]
/grammar json {"type":"object","properties":{"label":{"enum":["apply","skip"]},"score":{"type":"integer"}}}
/grammar off
```

- One line, the argument is JSON on the same line. It arms a grammar for the **next reply only**; after that reply
  the grammar is dropped (send it again for the next one). `/grammar off` drops an armed grammar.
- stderr at once: `GRAMMAR_READY choices (3)` / `GRAMMAR_READY json`, or `GRAMMAR_ERROR <why>` (bad JSON, an
  unsupported schema keyword, an empty list). On an error nothing is armed.
- stderr after the constrained reply: `GRAMMAR_DONE ok <kind>, <n> tokens, mask <ms> ms/token` or
  `GRAMMAR_DONE incomplete <kind> (reply stopped early|dead end)`. `ok` means the reply on stdout is exactly one
  of the choices / valid JSON of the schema. `(cut to fit the token budget)` is added when the budget forced the
  value to close early (a string was cut short).
- `choices`: the reply is exactly one of the strings, byte for byte (no quotes, no trailing newline). A choice may
  be a prefix of another.
- `json`: compact JSON (no whitespace except at most one space after `:` and `,`). Supported schema subset:

| schema | output |
|---|---|
| `{"type":"object","properties":{...}}` | **every** property, **in the order given**, no others (`required` is ignored: all are emitted) |
| `{"type":"array","items":S,"minItems":n,"maxItems":n}` | an array of S |
| `{"type":"string","minLength":n,"maxLength":n}` | a JSON string (lengths in code points; escapes allowed; valid UTF-8) |
| `{"type":"integer"}` | `-?(0\|[1-9][0-9]*)`, at most 15 digits |
| `{"type":"number"}` | an integer with an optional fraction of at most 10 digits, no exponent |
| `{"type":"boolean"}`, `{"type":"null"}` | `true`/`false`, `null` |
| `{"enum":[...]}`, `{"const":v}` | one of those literals (strings, numbers, booleans, null) |

  Anything else (`anyOf`, `$ref`, `pattern`, type unions, ...) is a `GRAMMAR_ERROR`, never silently ignored. A
  schema without `type` is an object if it has `properties`, an array if it has `items`.
- Token budget: the reply cap (`/params` for bonsai and functiongemma, `<max>` of the `GEN` header for lfm) is the
  budget. Every step only allows tokens after which the shortest way to finish the value still fits, so a reply
  whose budget covers the shortest valid value always ends `ok` (a long string is cut and closed).
- Masking: the logits row of every step is masked on the host before sampling or argmax: tokens that cannot
  continue a valid reply get `-inf`. End-of-turn is allowed exactly when the value is complete; once nothing can
  follow, the engine ends the reply without another step. Works with any temperature.
- Per engine: bonsai-2-5-27b runs a grammar reply without its reasoning block and without MTP, whatever `/think`
  and `/mtp` say (plain decoding with a 1 MB logits read per token instead of the GPU argmax). lfm2-5-350m skips
  its GPU-argmax fast path for that reply. functiongemma-270m-it reads the logits row instead of its GPU argmax.

### Where it lives

[`src/common/nnopt_grammar.h`](../src/common/nnopt_grammar.h), header-only, included by the three engines
(`target_include_directories(... ${CMAKE_SOURCE_DIR}/../../common)`). A choice list (or a JSON enum) is a byte
trie of the allowed strings; a JSON schema compiles to a byte-level pushdown matcher (a small stack of frames, one
per open value). The vocabulary is indexed once (at the first `/grammar`) as each token's output bytes, bucketed by
first byte, so a step only feeds the tokens whose first byte the matcher accepts; inside a free string, plain-text
tokens are accepted in bulk. Special tokens (`<|im_start|>`, `<start_of_turn>`, ...) are never allowed.

Host tests: `src/common/tests/run_tests.sh` (unit cases, random walks over a synthetic vocabulary, random walks
with tight token budgets); `--vocab <engine> <tokenizer file>` repeats the walks over that engine's real
vocabulary. CI runs the first part on every PR.

## functiongemma-270m-it `--serve`

New in this change (the binary had no warm mode). Style of bonsai-2-5-27b's session:

| stdin | |
|---|---|
| `/system <n>` newline, n bytes, newline | developer turn (function declarations) for the following messages |
| `/msg <n>` newline, n bytes, newline | a message that may span lines; the reply follows |
| one line | a one-line message |
| `/params <maxTokens>` | reply cap (default 256) |
| `/grammar ...` | as above |
| `/newchat` | forget the `/system` text |
| byte `0x18` | Stop |
| `/quit` | exit |

stdout: the reply. stderr: `SERVE_READY stop` once loaded, then per reply `[serve] turn: ...`, `BENCHMARK` lines
and `✓ turn` (the end marker). Each message is its own conversation: `<bos>`, the developer turn if any, the user
turn, then `<start_of_turn>model`. Greedy.

## Measured on phones

Google Device Run, 2026-12-05. bonsai-2-5-27b on a Galaxy S26+, the small models on a Galaxy S26. Prompts: 20 choice
lists and 20 JSON schemas taken from the job agent's work (is it remote, which ATS, extract salary, describe form
fields, ...), fake data only.

| | bonsai-2-5-27b | functiongemma-270m-it | lfm2-5-350m |
|---|---|---|---|
| `/grammar choices`, valid | 20/20 | 20/20 | 20/20 (x4 runs) |
| `/grammar json`, valid (parsed and checked against the schema) | 20/20 | 20/20 | 20/20 (x4 runs) |
| mask cost per token, mean (max) | 4.8 ms (27 ms) | 1.5 ms (3.1 ms) | 0.3 ms (0.9 ms) |
| grammar reply: first token / decode | 2.7 s / 5.5 tok/s (MTP off) | 0.3 s / 44 tok/s | |
| plain reply after the 40 grammar replies | normal (grammar does not stick) | normal | see below |

- bonsai-2-5-27b goldens (one-shot path, 6 prompts x 32 tokens): identical to the reference.
- No cost when off: same prompt, uncapped, MTP on, origin/main binary vs this one, alternated twice:
  11.97 / 10.92 / 11.22 / 10.92 tok/s vs 11.22 / 11.31 / 11.14 / 10.70 tok/s (same spread).
- Speed cap with MTP on, from the engine's own per-token timestamps:

| cap | tokens | mean | most tokens in any 5 s | shortest gap |
|---|---|---|---|---|
| none | 200 | 11.05 tok/s | 62 | 0 ms (MTP pairs) |
| 2 | 100 | 2.00 tok/s | 11 | 499 ms |
| 3 | 150 | 3.00 tok/s | 16 | 331 ms |
| 5 | 250 | 5.00 tok/s | 26 | 197 ms |

  `/rate 2` then `/rate 5` mid-reply: 2.00 tok/s before, 5.11 tok/s after (a change of cap can let the catch-up
  window's worth of tokens through at once). Stop during a 2 s wait at `/rate 0.5`: the wait ended at once and
  the reply stopped (about 0.1 s from the Stop byte to the end of the reply).
- Settings scrolling (`input swipe` loop, `dumpsys gfxinfo`, 120 Hz) while Bonsai writes an essay: janky frames
  1.4% with no engine, 2.2% with GPU yield on, 1.8% with yield on and `/rate 3`. With the 27B loaded the phone has
  about 0.85 GB free, and Android killed Settings in every uncapped, yield-off window we tried (2 sessions), so
  there is no clean yield-off number from these runs. While Settings scrolls, Bonsai's speed drops (about 7 to 2.5
  tok/s uncapped with yield; it varies with memory pressure).

**lfm2-5-350m on the Galaxy S26 (not caused by this change):** the Release build (what Edgi ships) writes garbage
on this phone at origin/main too: same output byte for byte from origin/main and from this branch, Release and
Debug, in one A/B session. Debug builds are coherent at first but drift over a long `--serve` session. Grammar
output is still 100% valid in every build, but the text inside it is only as good as the engine. The Convolution
layer also never clears its rolling state when a request starts again at position 0
(`Convolution::forward` ignores `start_pos`); clearing it did not remove the drift on the phone, so it is left for
a separate fix.
