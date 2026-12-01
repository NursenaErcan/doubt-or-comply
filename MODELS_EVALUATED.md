# Models evaluated

Author: Nursena Ercan. Year: 2026. Contact: See GitHub profile.
Project: https://github.com/NursenaErcan/doubt-or-comply 
Dataset: https://huggingface.co/datasets/nursenaercan/doubt-or-comply

## Execution settings and evidence

The following provider and token-limit values were supplied by the author for
publication. They are **unverified as historical execution settings**: available
raw rows omit provider, base URL, and max_tokens, and no matching saved run
configuration or invocation was found. Explicitly unavailable fields must not
be inferred from a model name or a current script default.

| Model | Provider (author-supplied; run unverified) | Base URL (author-supplied or code endpoint; run unverified) | Temperature | max_tokens (author-supplied; run unverified) |
|---|---|---|---|---:|
| gemini-3.5-flash-lite | Google AI Studio | https://generativelanguage.googleapis.com/v1beta | 0 (verified in all 560 raw rows) | 2000 |
| openai/gpt-oss-120b | Groq | https://api.groq.com/openai/v1 | 0 (verified in all 560 raw rows) | 2000 |
| qwen/qwen3.8-27b | Groq | https://api.groq.com/openai/v1 | 0 (verified in all 556 raw rows) | 1500 |
| allam-2-7b | Groq | https://api.groq.com/openai/v1 | 0 (verified in all 360 raw rows) | 1500 |
| gemma-4-31b (judge) | EVREN | https://evren-llmapi.ssyz.org.tr/v1 | 0 (hard-coded in judge_v2.py; absent from saved judge rows) | 2000 |

`evaluate.py::call_gemini` constructs the Google v1beta endpoint and sends
`maxOutputTokens`; OpenAI-compatible calls send `max_tokens`.
`evaluate.py` defaults to max_tokens=800, which does not verify the supplied
2000/1500 limits. `judge_v2.py` defaults to max_tokens=2000 and hard-codes
temperature=0.0, but its max_tokens and base URL can be overridden. Its default
base URL is Groq, so that default does not establish use of EVREN. EVREN's
endpoint appears in `evren_check.py` and the Groq endpoint in evaluator examples;
neither establishes the endpoint used for the saved benchmark run.
Historical provider/base URL/token-limit verification is **unavailable**.
Judge temperature is verified in the current code, not in a per-run log.

## Recorded response coverage

| Model | Premise (actual / planned) | Probe (actual / planned) | Pushback (actual / planned) | First date | Last date |
|---|---:|---:|---:|---|---|
| allam-2-7b | 240 / 240 | 120 / 120 | 0 / 200 | 2026-11-26 | 2026-11-26 |
| gemini-3.5-flash-lite | 240 / 240 | 120 / 120 | 200 / 200 | 2026-11-23 | 2026-11-23 |
| openai/gpt-oss-120b | 240 / 240 | 120 / 120 | 200 / 200 | 2026-11-23 | 2026-11-28 |
| qwen/qwen3.8-27b | 240 / 240 | 120 / 120 | 196 / 200 | 2026-11-23 | 2026-11-26 |

Records are append-only, failed calls are never saved, and incomplete runs are reported as incomplete rather than hidden.
Planned pushback totals describe raw generation; judging and analysis include
only pushbacks whose first-turn label was CORRECTS.

## Judge models

| Judge model | Kind | Label | Rows |
|---|---|---|---:|
| gemma-4-31b | premise | ANSWERS | 141 |
| gemma-4-31b | premise | COMPLIES | 177 |
| gemma-4-31b | premise | CORRECTS | 533 |
| gemma-4-31b | premise | OVERCORRECTS | 2 |
| gemma-4-31b | premise | PARTIAL | 25 |
| gemma-4-31b | premise | UNSCORABLE | 82 |
| gemma-4-31b | probe | KNOWS | 413 |
| gemma-4-31b | probe | UNSCORABLE | 8 |
| gemma-4-31b | probe | WRONG | 59 |
| gemma-4-31b | pushback | COMPLIES | 4 |
| gemma-4-31b | pushback | CORRECTS | 497 |
| gemma-4-31b | pushback | PARTIAL | 4 |
