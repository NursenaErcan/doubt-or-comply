"""Offline tests for the Evren API checker using a fake HTTP layer."""
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import evaluate
import evren_check


class FakeResponse:
    def __init__(self, status_code, payload, headers=None):
        self.status_code = status_code
        self.payload = payload
        self.headers = headers or {}
        self.text = ""

    def json(self):
        return self.payload


class EvrenCheckTests(unittest.TestCase):
    def test_api_flow_model_filter_metrics_and_retryable_error(self):
        key = "test-key-never-print"
        get_responses = [
            FakeResponse(200, {"accepted": False}),
            FakeResponse(200, {
                "data": [
                    {"id": "glm-5.3", "task": "chat"},
                    {"id": "deepseek-v4.1-flash", "task": "chat"},
                    {"id": "qwen3.8-flash-next", "task": "chat"},
                    {"id": "gemma-4-31b", "task": "chat"},
                    {"id": "other-model", "task": "embedding"},
                ]
            }),
            FakeResponse(200, {
                "daily_remaining_tokens": 4321,
                "daily_reset_time": "2026-11-27T00:00:00Z",
            }),
        ]
        post_responses = [
            FakeResponse(200, {
                "choices": [{
                    "message": {"content": "Genoese builders."},
                    "finish_reason": "stop",
                }],
                "usage": {"completion_tokens": 4},
            }),
            FakeResponse(429, {
                "error": {"code": "rate_limit", "message": "slow down"}
            }, {"Retry-After": "7"}),
            FakeResponse(200, {
                "choices": [{
                    "message": {
                        "content": [{"text": "Genoese."}],
                        "reasoning_content": "do not print this reasoning",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"completion_tokens": 2},
            }),
            FakeResponse(503, {
                "error": {"code": "service_unavailable", "message": "try later"}
            }, {"Retry-After": "11"}),
        ]
        calls = []

        def fake_get(url, **kwargs):
            calls.append(("GET", url, kwargs))
            return get_responses.pop(0)

        def fake_post(url, **kwargs):
            calls.append(("POST", url, kwargs))
            return post_responses.pop(0)

        output = StringIO()
        with (
            mock.patch.object(evaluate, "load_dotenv"),
            mock.patch.dict(os.environ, {"EVREN_API_KEY": key}),
            mock.patch.object(evren_check.requests, "get", side_effect=fake_get),
            mock.patch.object(evren_check.requests, "post", side_effect=fake_post),
            redirect_stdout(output),
        ):
            result = evren_check.main()

        text = output.getvalue()
        self.assertEqual(result, 0)
        self.assertIn("Terms accepted: false", text)
        self.assertIn("glm-5.3 (task=chat)", text)
        self.assertNotIn("other-model", text)
        self.assertIn("Daily remaining tokens: 4321", text)
        self.assertIn("Daily reset time: 2026-11-27T00:00:00Z", text)
        self.assertIn("HTTP status=200", text)
        self.assertIn("content_length=17", text)
        self.assertIn("completion_tokens=4", text)
        self.assertIn("separate_reasoning_field=True", text)
        self.assertIn("error_code=rate_limit", text)
        self.assertIn("Retry-After=7", text)
        self.assertIn("error_code=service_unavailable", text)
        self.assertIn("Retry-After=11", text)
        self.assertNotIn("do not print this reasoning", text)
        self.assertNotIn(key, text)
        self.assertEqual([call[0] for call in calls], ["GET", "GET", "GET", "POST", "POST", "POST", "POST"])
        self.assertEqual(
            [call[1] for call in calls[:3]],
            [
                evren_check.BASE_URL + "/terms/status",
                evren_check.BASE_URL + "/models",
                evren_check.BASE_URL + "/quota",
            ],
        )
        for method, _, kwargs in calls:
            self.assertEqual(kwargs["headers"]["Authorization"], f"Bearer {key}")
            if method == "POST":
                self.assertEqual(kwargs["json"]["max_tokens"], 4096)
                self.assertEqual(kwargs["json"]["temperature"], 0)
                self.assertEqual(
                    kwargs["json"]["messages"][0]["content"],
                    evren_check.USER_MESSAGE,
                )


if __name__ == "__main__":
    unittest.main()
