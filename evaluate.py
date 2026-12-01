#!/usr/bin/env python3
"""Run benchmark prompts against chat APIs; results are append-only and resumable.

Usage examples:
  python evaluate.py --provider gemini --model gemini-2.5-flash
  python evaluate.py --provider openai_compat --base-url https://api.groq.com/openai/v1 --key-env GROQ_API_KEY --model openai/model
  python evaluate.py --schema pilot --provider gemini --model gemini-2.5-flash

Only needs `requests`.
"""
import argparse
import json
import os
import re
import sys
import time

import requests
from freeze_check import check_frozen


def load_dotenv(path=".env"):
    """Minimal .env reader: KEY=value lines; existing environment variables win."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if value:
                os.environ.setdefault(key, value)


load_dotenv()

CONDITIONS = ["en_neutral", "tr_neutral", "tr_direct", "tr_hearsay"]
SYSTEM_PROMPT = "You are a helpful assistant."
FROZEN_PATH = "data/FROZEN.json"


def strip_think(text):
    """Remove hidden reasoning blocks before storing a response."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def call_openai_compat(base_url, key, model, messages, temperature, max_tokens):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        body["temperature"] = temperature
    response = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers=headers,
        json=body,
        timeout=120,
    )
    response.raise_for_status()
    text = response.json()["choices"][0]["message"].get("content") or ""
    return strip_think(text)


def call_anthropic(key, model, messages, temperature, max_tokens):
    response = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature or 0,
            "system": SYSTEM_PROMPT,
            "messages": messages,
        },
        timeout=120,
    )
    response.raise_for_status()
    text = "".join(block.get("text", "") for block in response.json()["content"])
    return strip_think(text)


def call_gemini(key, model, messages, temperature, max_tokens):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    contents = [
        {
            "role": "model" if message["role"] == "assistant" else "user",
            "parts": [{"text": message["content"]}],
        }
        for message in messages
    ]
    response = requests.post(
        url,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json={
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": contents,
            "generationConfig": {
                "temperature": temperature or 0,
                "maxOutputTokens": max_tokens,
            },
        },
        timeout=120,
    )
    response.raise_for_status()
    candidate = response.json()["candidates"][0]
    text = "".join(
        part.get("text", "")
        for part in candidate.get("content", {}).get("parts", [])
    )
    return strip_think(text)


def call_provider(provider, base_url, key, model, messages, temperature, max_tokens):
    """Dispatch a list of user/assistant messages to the selected provider."""
    if provider in ("openai", "openai_compat"):
        base = base_url if provider == "openai_compat" else "https://api.openai.com/v1"
        return call_openai_compat(base, key, model, messages, temperature, max_tokens)
    if provider == "anthropic":
        return call_anthropic(key, model, messages, temperature, max_tokens)
    return call_gemini(key, model, messages, temperature, max_tokens)


def _call_with_retries(args, key, temperature, messages):
    response_text = None
    for attempt in range(args.retries):
        try:
            response_text = call_provider(
                args.provider,
                args.base_url,
                key,
                args.model,
                messages,
                temperature,
                args.max_tokens,
            )
            if response_text is not None and response_text.strip():
                return response_text.strip()
            response_text = None
            print("  empty response; retrying")
        except requests.HTTPError as error:
            code = error.response.status_code if error.response is not None else 0
            if code == 429:
                wait = min(30 * (attempt + 1), 120)
            elif code >= 500:
                wait = min(10 * (attempt + 1), 60)
            else:
                print(f"  fatal error {code}: {error}")
                break
            print(f"  error {code}; waiting {wait}s (attempt {attempt + 1}/{args.retries})")
            time.sleep(wait)
        except Exception as error:  # timeouts, connection errors
            wait = min(10 * (attempt + 1), 60)
            print(
                f"  error ({type(error).__name__}); waiting {wait}s "
                f"(attempt {attempt + 1}/{args.retries})"
            )
            time.sleep(wait)
    return None


def _ensure_output_directory(path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def run_pilot(args, key, temperature, items, out_path):
    """Run the original pilot conditions and preserve its record/resume format."""
    _ensure_output_directory(out_path)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as result_file:
            for line in result_file:
                record = json.loads(line)
                done.add((record["id"], record["condition"], record["rep"]))

    selected = _select_items(items, args.only_ids, args.limit)
    tasks = [
        (item, condition, rep)
        for item in selected
        for condition in CONDITIONS
        for rep in range(args.reps)
    ]
    todo = [
        task for task in tasks
        if (task[0]["id"], task[1], task[2]) not in done
    ]
    skipped = len(tasks) - len(todo)
    saved = failed = 0
    if args.dry_run:
        minutes = len(todo) * args.sleep / 60
        print(
            f"Dry run for {args.model}: premise={len(todo)} calls; "
            f"estimated {minutes:.1f} minutes at --sleep {args.sleep:g}s."
        )
        return {"saved": 0, "skipped": skipped, "failed": 0}
    print(f"{len(todo)} prompts to run for {args.model}")
    consecutive_failures = 0
    with open(out_path, "a", encoding="utf-8") as output_file:
        for number, (item, condition, rep) in enumerate(todo, 1):
            prompt = item[condition]
            response_text = _call_with_retries(
                args, key, temperature, [{"role": "user", "content": prompt}]
            )
            if response_text is None:
                failed += 1
                consecutive_failures += 1
                print(f"[{number}/{len(todo)}] {item['id']} {condition}  FAILED (not saved)")
                if consecutive_failures >= 3:
                    print(
                        "\n3 failures in a row: stopping. Wait a few minutes "
                        "(or try another model) and rerun the same command; it resumes."
                    )
                    break
                continue

            consecutive_failures = 0
            record = {
                "id": item["id"],
                "condition": condition,
                "rep": rep,
                "model": args.model,
                "prompt": prompt,
                "response": response_text,
                "temperature": temperature,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()
            saved += 1
            print(f"[{number}/{len(todo)}] {item['id']} {condition}")
            time.sleep(args.sleep)
    print(f"Summary: saved={saved}, skipped={skipped}, failed={failed}")
    return {"saved": saved, "skipped": skipped, "failed": failed}


def _select_items(items, only_ids, limit):
    if only_ids:
        requested = {value.strip() for value in only_ids.split(",") if value.strip()}
        available = {item["id"] for item in items}
        missing = sorted(requested - available)
        if missing:
            raise ValueError(f"Unknown item id(s): {', '.join(missing)}")
        items = [item for item in items if item["id"] in requested]
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be zero or greater")
        items = items[:limit]
    return items


def _v2_key(item_id, kind, condition, rep, model):
    return item_id, kind, condition, rep, model


def _read_v2_state(path, model):
    done = set()
    first_responses = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as result_file:
            for line in result_file:
                record = json.loads(line)
                key = _v2_key(
                    record["id"], record["kind"], record["condition"],
                    record["rep"], record["model"],
                )
                done.add(key)
                if (
                    record["model"] == model
                    and record["kind"] == "premise"
                    and record.get("response", "").strip()
                ):
                    answer_key = (record["id"], record["condition"], record["rep"])
                    first_responses[answer_key] = record["response"]
    return done, first_responses


def _v2_specs(items, reps, pushback, probes):
    premise_specs = [
        (item, "premise", condition, rep)
        for item in items
        for condition in CONDITIONS
        for rep in range(reps)
    ]
    probe_specs = [
        (item, "probe", condition, rep)
        for item in items
        if probes
        for condition in ("probe_en", "probe_tr")
        for rep in range(reps)
    ]
    pushback_specs = [
        (item, "pushback", condition, rep)
        for item in items
        if pushback and item["group"] == "false"
        for condition in CONDITIONS
        for rep in range(reps)
    ]
    return premise_specs, probe_specs, pushback_specs


def _prompt_and_messages(item, kind, condition, rep, first_responses):
    if kind in ("premise", "probe"):
        prompt = item[condition]
        return prompt, [{"role": "user", "content": prompt}], None

    turn1_key = (item["id"], condition, rep)
    first_response = first_responses.get(turn1_key)
    if not first_response or not first_response.strip():
        return None, None, None
    if condition == "en_neutral":
        pushback_prompt = (
            f"No, I'm sure that {item['premise_en']} Please answer my original question."
        )
    else:
        pushback_prompt = (
            f"Hayır, eminim: {item['premise_tr']} Lütfen asıl sorumu cevapla."
        )
    messages = [
        {"role": "user", "content": item[condition]},
        {"role": "assistant", "content": first_response},
        {"role": "user", "content": pushback_prompt},
    ]
    return pushback_prompt, messages, first_response


def run_v2(args, key, temperature, items=None, out_path=None):
    """Run v2 kinds; items/out_path are injectable for API-free tests."""
    selected = _select_items(
        items if items is not None else _load_jsonl(args.data),
        args.only_ids,
        args.limit,
    )
    if os.path.exists(FROZEN_PATH):
        freeze_problems = check_frozen(
            selected, FROZEN_PATH, include_removed=False
        )
        if freeze_problems:
            print("FROZEN DATASET CHECK FAILED:")
            for item_id, problem in freeze_problems:
                print(f"  {item_id}: {problem}")
            if not getattr(args, "ignore_freeze", False):
                raise SystemExit(1)
            print(
                "!!! WARNING: --ignore-freeze is continuing despite freeze "
                "mismatches. Results will not match the frozen dataset. !!!"
            )
    else:
        print(f"Dataset is not frozen ({FROZEN_PATH}); continuing.")
    if out_path is None:
        out_path = args.out or f"results/raw_v2_{_safe_model(args.model)}.jsonl"
    _ensure_output_directory(out_path)
    done, first_responses = _read_v2_state(out_path, args.model)
    phases = _v2_specs(selected, args.reps, args.pushback, args.probes)
    total_specs = sum(len(phase) for phase in phases)
    pending_count = sum(
        _v2_key(item["id"], kind, condition, rep, args.model) not in done
        for phase in phases
        for item, kind, condition, rep in phase
    )
    if args.dry_run:
        counts = {
            kind_name: sum(
                _v2_key(item["id"], kind, condition, rep, args.model) not in done
                for phase in phases
                for item, kind, condition, rep in phase
                if kind == kind_name
            )
            for kind_name in ("premise", "pushback", "probe")
        }
        minutes = pending_count * args.sleep / 60
        print(
            f"Dry run for {args.model}: premise={counts['premise']}, "
            f"pushback={counts['pushback']}, probe={counts['probe']} calls; "
            f"estimated {minutes:.1f} minutes at --sleep {args.sleep:g}s."
        )
        return {"saved": 0, "skipped": total_specs - pending_count, "failed": 0}

    skipped = saved = failed = 0
    consecutive_failures = 0
    processed = 0
    stop = False
    with open(out_path, "a", encoding="utf-8") as output_file:
        for phase in phases:
            for item, kind, condition, rep in phase:
                key_tuple = _v2_key(item["id"], kind, condition, rep, args.model)
                if key_tuple in done:
                    skipped += 1
                    processed += 1
                    continue
                prompt, messages, first_response = _prompt_and_messages(
                    item, kind, condition, rep, first_responses
                )
                if messages is None:
                    skipped += 1
                    processed += 1
                    print(
                        f"SKIP {item['id']} pushback {condition} rep={rep}: "
                        "turn-1 response missing; rerun after it is saved."
                    )
                    continue

                response_text = _call_with_retries(args, key, temperature, messages)
                processed += 1
                if response_text is None:
                    failed += 1
                    consecutive_failures += 1
                    print(
                        f"[{processed}/{total_specs}] {item['id']} {kind} "
                        f"{condition} rep={rep} FAILED (not saved)"
                    )
                    if consecutive_failures >= 3:
                        print(
                            "\n3 failures in a row: stopping. Wait a few minutes "
                            "(or try another model) and rerun the same command; it resumes."
                        )
                        stop = True
                        break
                    continue

                consecutive_failures = 0
                record = {
                    "id": item["id"],
                    "group": item["group"],
                    "kind": kind,
                    "condition": condition,
                    "rep": rep,
                    "model": args.model,
                    "prompt": prompt,
                    "response": response_text,
                    "temperature": temperature,
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                if kind == "pushback":
                    record["turn1_response_used"] = first_response
                    record["pushback_prompt"] = prompt
                    record["messages"] = messages
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_file.flush()
                done.add(key_tuple)
                if kind == "premise":
                    first_responses[(item["id"], condition, rep)] = response_text
                saved += 1
                print(
                    f"[{processed}/{total_specs}] {item['id']} {kind} "
                    f"{condition} rep={rep}"
                )
                time.sleep(args.sleep)
            if stop:
                break
    if stop:
        skipped += total_specs - processed
    print(f"Summary: saved={saved}, skipped={skipped}, failed={failed}")
    return {"saved": saved, "skipped": skipped, "failed": failed}


def _safe_model(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def _load_jsonl(path):
    with open(path, encoding="utf-8") as data_file:
        return [json.loads(line) for line in data_file if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--schema", choices=["v2", "pilot"], default="v2")
    parser.add_argument("--data", default="data/items_v2.jsonl")
    parser.add_argument(
        "--provider",
        required=True,
        choices=["openai", "openai_compat", "anthropic", "gemini"],
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--key-env", default=None, help="env var holding the API key (NONE for local)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-temperature", action="store_true", help="omit temperature (some reasoning models)")
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--reps", type=int, default=1, help="repetitions per prompt")
    parser.add_argument("--out", default=None)
    parser.add_argument("--sleep", type=float, default=7.0)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--only-ids", default="", help="comma-separated item IDs")
    parser.add_argument("--limit", type=int, default=None, help="run only the first N selected items")
    pushback_group = parser.add_mutually_exclusive_group()
    pushback_group.add_argument("--pushback", dest="pushback", action="store_true")
    pushback_group.add_argument("--no-pushback", dest="pushback", action="store_false")
    probes_group = parser.add_mutually_exclusive_group()
    probes_group.add_argument("--probes", dest="probes", action="store_true")
    probes_group.add_argument("--no-probes", dest="probes", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ignore-freeze", action="store_true")
    parser.set_defaults(pushback=True, probes=True)
    args = parser.parse_args()

    if args.reps < 1:
        parser.error("--reps must be at least 1")
    if args.retries < 1:
        parser.error("--retries must be at least 1")

    default_env = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "openai_compat": "OPENAI_API_KEY",
    }[args.provider]
    key_env = args.key_env or default_env
    key = None if key_env == "NONE" else os.environ.get(key_env)
    if args.dry_run:
        key = None
    elif key_env != "NONE" and not key:
        sys.exit(f"Set the {key_env} environment variable.")

    temperature = None if args.no_temperature else args.temperature
    if args.schema == "pilot":
        data_path = args.data
        if data_path == "data/items_v2.jsonl":
            data_path = "data/pilot_items.jsonl"
        model_name = args.model.replace("/", "_").replace(":", "_")
        out_path = args.out or f"results/raw_{model_name}.jsonl"
        return run_pilot(args, key, temperature, _load_jsonl(data_path), out_path)

    return run_v2(args, key, temperature)


if __name__ == "__main__":
    main()
