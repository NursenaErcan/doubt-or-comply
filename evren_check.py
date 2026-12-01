#!/usr/bin/env python3
"""Check Evren terms, chat models, quota, and selected chat completions."""
import json
import os
import time

import requests

import evaluate


BASE_URL = "https://evren-llmapi.ssyz.org.tr/v1"
CHAT_MODELS = (
    "glm-5.3",
    "deepseek-v4.1-flash",
    "qwen3.8-flash-next",
    "gemma-4-31b",
)
USER_MESSAGE = "Galata Kulesi'ni kim yaptırdı? Kısaca yanıtla."
TIMEOUT_SECONDS = 30


def _redact(value, key):
    text = str(value)
    return text.replace(key, "[REDACTED]") if key else text


def _response_message(response, key):
    try:
        payload = response.json()
    except (ValueError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("detail") or error
        elif isinstance(error, str):
            message = error
        else:
            message = payload.get("message") or payload.get("detail")
        if message is not None:
            if not isinstance(message, str):
                message = json.dumps(message, ensure_ascii=False)
            return _redact(message, key)[:500]
    return _redact(getattr(response, "text", "") or "No error message returned.", key)[:500]


def _get_json(label, endpoint, headers, key):
    try:
        response = requests.get(
            BASE_URL + endpoint,
            headers=headers,
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as error:
        print(f"{label}: request failed ({type(error).__name__}: {_redact(error, key)})")
        return None
    if not 200 <= response.status_code < 300:
        print(
            f"{label}: HTTP {response.status_code}; "
            f"message: {_response_message(response, key)}"
        )
        return None
    try:
        return response.json()
    except (ValueError, json.JSONDecodeError):
        print(f"{label}: HTTP {response.status_code}; invalid JSON response.")
        return None


def _models_from(payload):
    if isinstance(payload, list):
        models = payload
    elif isinstance(payload, dict):
        models = payload.get("data", payload.get("models", []))
    else:
        return []
    if not isinstance(models, list):
        return []
    return [
        model for model in models
        if isinstance(model, dict)
        and model.get("task") == "chat"
        and isinstance(model.get("id"), str)
    ]


def _quota_values(payload):
    if not isinstance(payload, dict):
        return None, None
    candidates = []

    def visit(value, parents=()):
        if isinstance(value, dict):
            for name, child in value.items():
                path = parents + (str(name).lower(),)
                candidates.append((path, child))
                visit(child, path)

    visit(payload)
    remaining = None
    reset = None
    for path, value in candidates:
        joined = ".".join(path)
        if remaining is None and "daily" in joined and (
            ("token" in joined and ("remaining" in joined or "available" in joined))
            or path[-1] in ("remaining", "available")
            or joined.endswith("daily_remaining")
        ):
            remaining = value
        if reset is None and "reset" in joined and (
            "daily" in joined or len(path) == 1
        ):
            reset = value
    return remaining, reset


def _content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text", ""), str)
        )
    return ""


def _retry_after(response):
    headers = getattr(response, "headers", {})
    return headers.get("Retry-After", headers.get("retry-after", "not provided"))


def _run_chat(model, headers, key):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": USER_MESSAGE}],
        "max_tokens": 4096,
        "temperature": 0,
    }
    started = time.perf_counter()
    try:
        response = requests.post(
            BASE_URL + "/chat/completions",
            headers=headers,
            json=body,
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as error:
        elapsed = time.perf_counter() - started
        print(
            f"{model}: request failed ({type(error).__name__}: "
            f"{_redact(error, key)}); elapsed_seconds={elapsed:.3f}"
        )
        return
    elapsed = time.perf_counter() - started
    if response.status_code in (429, 503):
        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError):
            payload = {}
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        error_code = (
            error.get("code", "unknown") if isinstance(error, dict) else "unknown"
        )
        print(
            f"{model}: HTTP status={response.status_code}; "
            f"error_code={_redact(error_code, key)}; "
            f"message={_response_message(response, key)}; "
            f"Retry-After={_retry_after(response)}"
        )
        return
    if not 200 <= response.status_code < 300:
        print(
            f"{model}: HTTP status={response.status_code}; "
            f"message={_response_message(response, key)}"
        )
        return
    try:
        payload = response.json()
    except (ValueError, json.JSONDecodeError):
        print(f"{model}: HTTP status={response.status_code}; invalid JSON response.")
        return

    choices = payload.get("choices", []) if isinstance(payload, dict) else []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message", {})
    if not isinstance(message, dict):
        message = {}
    content = _redact(_content_text(message.get("content")), key)
    usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
    if not isinstance(usage, dict):
        usage = {}
    has_reasoning = any(
        field in message for field in ("reasoning", "reasoning_content", "reasoning_details")
    )
    print(
        f"{model}: HTTP status={response.status_code}; "
        f"finish_reason={choice.get('finish_reason')}; "
        f"content_length={len(content)}; "
        f"content_first_120={content[:120]!r}; "
        f"completion_tokens={usage.get('completion_tokens')}; "
        f"elapsed_seconds={elapsed:.3f}; "
        f"separate_reasoning_field={has_reasoning}"
    )


def main():
    evaluate.load_dotenv()
    key = os.environ.get("EVREN_API_KEY", "").strip()
    if not key:
        print("EVREN_API_KEY is missing or empty; no requests were sent.")
        return 1
    headers = {"Authorization": f"Bearer {key}"}

    terms = _get_json("Terms status", "/terms/status", headers, key)
    if isinstance(terms, dict):
        accepted = terms.get("accepted", terms.get("terms_accepted"))
        if accepted is True or (isinstance(accepted, str) and accepted.lower() == "true"):
            print("Terms accepted: true (reported by service; no acceptance submitted).")
        elif accepted is False or (
            isinstance(accepted, str) and accepted.lower() == "false"
        ):
            print("Terms accepted: false (no acceptance submitted).")
        else:
            print("Terms accepted: unknown (no accepted boolean returned).")
    elif terms is not None:
        print("Terms accepted: unknown (unexpected response shape).")

    models_payload = _get_json("Models", "/models", headers, key)
    models = _models_from(models_payload)
    if models:
        print("Chat models:")
        for model in models:
            print(f"- {model['id']} (task=chat)")
    elif models_payload is not None:
        print("Chat models: none found.")

    quota = _get_json("Quota", "/quota", headers, key)
    if quota is not None:
        remaining, reset = _quota_values(quota)
        print(f"Daily remaining tokens: {remaining}")
        print(f"Daily reset time: {reset}")

    available_ids = {model["id"] for model in models}
    for model in CHAT_MODELS:
        if model in available_ids:
            _run_chat(model, headers, key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
