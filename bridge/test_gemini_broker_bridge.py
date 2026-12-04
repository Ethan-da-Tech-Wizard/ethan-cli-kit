#!/usr/bin/env python3
# PROGRAM:       test_gemini_broker_bridge.py — Unit and loopback HTTP integration tests for gemini_broker_bridge.
# PROGRAMMER:    Ethan CLI Kit Contributors
# LAST MODIFIED: 2026-12-04
# PURPOSE:       Verifies Gemini-to-OpenAI translation, tool-call reassembly, error handling, and token counting.

"""Unit and loopback HTTP integration tests for ``bridge/gemini_broker_bridge.py``.

Covers two verification layers using only the Python standard library:
1. Pure translation tests (``TestGeminiBrokerBridge``) validating Gemini-to-OpenAI
   and OpenAI-to-Gemini request/response transformations, tool schemas, ID pairing,
   JSON mode, thought stripping, and prompt/tool pruning.
2. Live loopback HTTP tests (``TestBridgeOverHttp``) spinning up ephemeral
   ``127.0.0.1:0`` mock backend and bridge servers to verify SSE streaming, tool-call
   reassembly, client disconnects, backend error passthrough, router short-circuiting,
   and ``countTokens`` fallback behavior.
"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest
import urllib.error
import urllib.request

# Ensure sibling bridge module is importable whether run directly or via unittest discovery.
BRIDGE_DIR = Path(__file__).resolve().parent
ROOT = BRIDGE_DIR.parent
sys.path.insert(0, str(BRIDGE_DIR))
sys.path.insert(0, str(ROOT / "scripts"))
import gemini_broker_bridge as bridge


class TestGeminiBrokerBridge(unittest.TestCase):
    """Pure unit tests for stateless Gemini <-> OpenAI payload translation helpers."""

    def test_gemini_to_openai_translation(self):
        """Verify multi-turn system, user, model messages and generationConfig fields map cleanly.

        Args:
            None.

        Returns:
            None.
        """
        gemini_input = {
            "systemInstruction": {
                "parts": [{"text": "You are a helpful assistant."}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "Hello, write a test."}]
                },
                {
                    "role": "model",
                    "parts": [{"text": "Here is the test."}]
                },
                {
                    "role": "user",
                    "parts": [{"text": "Make it shorter."}]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 512,
                "stopSequences": ["END"]
            }
        }

        openai_req = bridge.gemini_to_openai(gemini_input)

        # System instruction becomes role=system, followed by alternating user/assistant turns.
        self.assertEqual(len(openai_req["messages"]), 4)
        self.assertEqual(openai_req["messages"][0]["role"], "system")
        self.assertEqual(openai_req["messages"][0]["content"], "You are a helpful assistant.")
        self.assertEqual(openai_req["messages"][1]["role"], "user")
        self.assertEqual(openai_req["messages"][2]["role"], "assistant")
        self.assertEqual(openai_req["messages"][3]["role"], "user")
        self.assertEqual(openai_req["temperature"], 0.2)
        self.assertEqual(openai_req["max_tokens"], 512)
        self.assertEqual(openai_req["stop"], ["END"])

    def test_openai_to_gemini_translation(self):
        """Verify a standard OpenAI assistant completion maps into a Gemini STOP candidate.

        Args:
            None.

        Returns:
            None.
        """
        openai_resp = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "READY"
                    },
                    "finish_reason": "stop"
                }
            ]
        }

        gemini_resp = bridge.openai_to_gemini(openai_resp, model_name="local-qwen")
        self.assertIn("candidates", gemini_resp)
        self.assertEqual(len(gemini_resp["candidates"]), 1)
        first_candidate = gemini_resp["candidates"][0]
        self.assertEqual(first_candidate["content"]["parts"][0]["text"], "READY")
        self.assertEqual(first_candidate["content"]["role"], "model")
        self.assertEqual(first_candidate["finishReason"], "STOP")
        self.assertEqual(gemini_resp["modelVersion"], "local-qwen")

    def test_function_declarations_become_openai_tools(self):
        """Verify OpenAPI schemas, parametersJsonSchema, empty-arg tools, and ANY mode translate properly.

        Args:
            None.

        Returns:
            None.
        """
        req = bridge.gemini_to_openai({
            "contents": [{"role": "user", "parts": [{"text": "list files"}]}],
            "tools": [{"functionDeclarations": [
                {"name": "list_directory", "description": "List a folder",
                 "parameters": {"type": "OBJECT", "properties": {"path": {"type": "STRING", "nullable": True},
                                                                 "names": {"type": "ARRAY", "items": {"type": "STRING"}}},
                                "required": ["path"]}},
                {"name": "read_file", "parametersJsonSchema": {"type": "object", "properties": {"p": {"type": "string"}}}},
                {"name": "no_args"}]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}})
        tools = {t["function"]["name"]: t["function"] for t in req["tools"]}

        # Uppercase OpenAPI types must be lowercased and nullable flags stripped for llama.cpp.
        self.assertEqual(
            tools["list_directory"]["parameters"],
            {"type": "object", "properties": {"path": {"type": "string"},
                                              "names": {"type": "array", "items": {"type": "string"}}},
             "required": ["path"]},
        )
        self.assertEqual(tools["read_file"]["parameters"]["properties"]["p"], {"type": "string"})
        self.assertEqual(tools["no_args"]["parameters"], {"type": "object", "properties": {}})
        self.assertEqual(req["tool_choice"], "required")
        self.assertTrue(all(t["type"] == "function" for t in req["tools"]))

    def test_tool_mode_none_sends_no_tools(self):
        """Verify toolConfig mode NONE suppresses forwarding tool schemas to the backend.

        Args:
            None.

        Returns:
            None.
        """
        req = bridge.gemini_to_openai({
            "contents": [],
            "tools": [{"functionDeclarations": [{"name": "x"}]}],
            "toolConfig": {"functionCallingConfig": {"mode": "NONE"}},
        })
        self.assertNotIn("tools", req)

    def test_call_and_response_history_pairs_ids(self):
        """Verify synthetic FIFO call IDs and explicit call IDs pair tool calls with tool responses.

        Args:
            None.

        Returns:
            None.
        """
        req = bridge.gemini_to_openai({"contents": [
            {"role": "user", "parts": [{"text": "read a and b"}]},
            {"role": "model", "parts": [{"text": "Reading."},
                                        {"functionCall": {"name": "read_file", "args": {"p": "a"}}},
                                        {"functionCall": {"name": "read_file", "args": {"p": "b"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"output": "AAA"}}},
                                       {"functionResponse": {"name": "read_file", "response": {"error": "missing"}}}]},
            {"role": "model", "parts": [{"functionCall": {"name": "glob", "args": {}, "id": "g-7"}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "glob", "id": "g-7", "response": {"output": "x.py"}}}]},
        ]})
        m = req["messages"]

        # Confirm role ordering, unwrapped {"output": ...} text, and preserved explicit IDs.
        self.assertEqual([x["role"] for x in m], ["user", "assistant", "tool", "tool", "assistant", "tool"])
        self.assertEqual(m[1]["content"], "Reading.")
        self.assertEqual([c["id"] for c in m[1]["tool_calls"]], ["call_0", "call_1"])
        self.assertEqual(json.loads(m[1]["tool_calls"][1]["function"]["arguments"]), {"p": "b"})
        self.assertEqual((m[2]["tool_call_id"], m[2]["content"]), ("call_0", "AAA"))
        self.assertEqual((m[3]["tool_call_id"], json.loads(m[3]["content"])), ("call_1", {"error": "missing"}))
        self.assertEqual((m[4]["tool_calls"][0]["id"], m[5]["tool_call_id"]), ("g-7", "g-7"))

    def test_thought_parts_are_not_sent(self):
        """Verify internal Gemini thought parts are stripped before sending history to the model.

        Args:
            None.

        Returns:
            None.
        """
        req = bridge.gemini_to_openai({"contents": [{"role": "model", "parts": [
            {"text": "secret plan", "thought": True}, {"text": "answer"}]}]})
        self.assertEqual(req["messages"][0]["content"], "answer")

    def test_tool_calls_become_function_call_parts(self):
        """Verify valid OpenAI tool_calls become functionCall parts and malformed JSON becomes a notice.

        Args:
            None.

        Returns:
            None.
        """
        out = bridge.openai_to_gemini({
            "choices": [{"finish_reason": "tool_calls", "message": {
                "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"p": "a"}'}},
                    {"id": "c2", "type": "function", "function": {"name": "glob", "arguments": "{not json"}}]}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107},
        })
        cand = out["candidates"][0]
        self.assertEqual(cand["finishReason"], "STOP")
        self.assertEqual(cand["content"]["parts"][0], {"functionCall": {"name": "read_file", "args": {"p": "a"}, "id": "c1"}})
        self.assertTrue(cand["content"]["parts"][1]["text"].startswith("[bridge] the local model made a malformed call"))
        self.assertEqual(out["usageMetadata"]["totalTokenCount"], 107)

    def test_length_finish_and_empty_reply(self):
        """Verify OpenAI finish_reason='length' maps to MAX_TOKENS and empty content keeps a text part.

        Args:
            None.

        Returns:
            None.
        """
        cand = bridge.openai_to_gemini({"choices": [{"finish_reason": "length", "message": {"content": ""}}]})["candidates"][0]
        self.assertEqual(cand["finishReason"], "MAX_TOKENS")
        self.assertEqual(cand["content"]["parts"], [{"text": ""}])

    def test_json_mode_forwards_schema_except_router_classifier(self):
        """Verify JSON schema forwarding and accurate detection of Gemini CLI's router classifier.

        Args:
            None.

        Returns:
            None.
        """
        cfg = {"responseMimeType": "application/json", "responseSchema": {"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}}}
        req = bridge.gemini_to_openai({"contents": [], "generationConfig": cfg})
        self.assertEqual(req["response_format"], {"type": "json_object", "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}})
        self.assertFalse(bridge.is_router_classifier({"generationConfig": cfg}))
        self.assertTrue(bridge.is_router_classifier({"generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": {"properties": {"complexity_score": {}, "complexity_reasoning": {}}}}}))

    def test_prune_preamble_and_tools(self):
        """Verify prune_preamble shortens oversized system prompts and prune_tools drops tool schemas.

        Args:
            None.

        Returns:
            None.
        """
        long_system = "A" * 500
        req = bridge.gemini_to_openai({
            "systemInstruction": {"parts": [{"text": long_system}]},
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "tools": [{"functionDeclarations": [{"name": "tool1"}]}]
        }, prune_preamble=True, prune_tools=True)
        self.assertEqual(len(req["messages"]), 2)
        self.assertEqual(req["messages"][0]["role"], "system")
        self.assertIn("helpful local assistant", req["messages"][0]["content"])
        self.assertNotIn("tools", req)


class FakeBackend(BaseHTTPRequestHandler):
    """In-memory mock llama-server handler recording requests and replaying JSON or SSE fixtures."""

    reply, status, seen, sse, paths, endpoints = None, 200, [], None, [], {}

    def do_POST(self):
        """Record incoming POST payloads and reply via custom endpoint hooks, SSE stream, or static JSON.

        Args:
            None.

        Returns:
            None.
        """
        FakeBackend.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        FakeBackend.paths.append(self.path)

        # Allow tests to stub auxiliary llama-server routes such as /apply-template and /tokenize.
        if self.path in FakeBackend.endpoints:
            body = json.dumps(FakeBackend.endpoints[self.path](FakeBackend.seen[-1])).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if FakeBackend.sse is not None:
            body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in FakeBackend.sse).encode() + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
        else:
            body = json.dumps(FakeBackend.reply).encode()
            self.send_response(FakeBackend.status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        """Suppress mock HTTP server access logs during unit test execution.

        Args:
            *args: Standard ``BaseHTTPRequestHandler.log_message`` arguments (ignored).

        Returns:
            None.
        """
        pass


class TestBridgeOverHttp(unittest.TestCase):
    """End-to-end loopback HTTP integration tests exercising ``GeminiBridgeHandler``."""

    def setUp(self):
        """Start ephemeral mock backend and bridge HTTP servers on loopback port 0.

        Args:
            None.

        Returns:
            None.
        """
        self.backend = HTTPServer(("127.0.0.1", 0), FakeBackend)
        # Dynamically subclass GeminiBridgeHandler so each test points at its own ephemeral backend port.
        self.bridge = HTTPServer(("127.0.0.1", 0), type("H", (bridge.GeminiBridgeHandler,), {
            "backend_url": f"http://127.0.0.1:{self.backend.server_port}/v1/chat/completions", "api_key": "k"}))
        for server in (self.backend, self.bridge):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        FakeBackend.seen, FakeBackend.status, FakeBackend.sse, FakeBackend.paths, FakeBackend.endpoints = [], 200, None, [], {}

    def tearDown(self):
        """Shut down and close both ephemeral HTTP servers cleanly after each test.

        Args:
            None.

        Returns:
            None.
        """
        for server in (self.backend, self.bridge):
            server.shutdown()
            server.server_close()

    def post(self, path, body):
        """Send a JSON POST request to the test bridge and decode JSON or single-frame SSE replies.

        Args:
            path (str): Request path (including query string) on the bridge server.
            body (dict): JSON-serializable request payload.

        Returns:
            dict: Parsed JSON payload returned by the bridge.
        """
        req = urllib.request.Request(f"http://127.0.0.1:{self.bridge.server_port}{path}", data=json.dumps(body).encode())
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode()
        return json.loads(raw[len("data: "):] if raw.startswith("data: ") else raw)

    def test_streamed_tool_call_round_trip(self):
        """Verify SSE client requests work cleanly even when the backend replies with non-streamed JSON.

        Args:
            None.

        Returns:
            None.
        """
        FakeBackend.reply = {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "list_directory", "arguments": '{"path": "."}'}}]}}]}
        out = self.post("/v1beta/models/gemini-x:streamGenerateContent?alt=sse", {
            "contents": [{"role": "user", "parts": [{"text": "ls"}]}],
            "tools": [{"functionDeclarations": [{"name": "list_directory", "parametersJsonSchema": {"type": "object"}}]}]})
        self.assertEqual(out["candidates"][0]["content"]["parts"][0]["functionCall"]["args"], {"path": "."})
        self.assertEqual(FakeBackend.seen[0]["tools"][0]["function"]["name"], "list_directory")
        self.assertEqual(FakeBackend.seen[0]["model"], "local")

    def test_streamed_backend_tool_call_pieces_are_reassembled(self):
        """Verify streamed SSE text deltas and fragmented tool-call argument chunks reassemble accurately.

        Args:
            None.

        Returns:
            None.
        """
        def chunk(delta, finish=None):
            """Build a single OpenAI SSE delta chunk fixture.

            Args:
                delta (dict): Incremental delta fields (content and/or tool_calls).
                finish (str | None): Optional ``finish_reason`` for the terminal chunk.

            Returns:
                dict: OpenAI streaming chunk payload.
            """
            return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        FakeBackend.sse = [
            chunk({"content": "Let me look."}),
            chunk({"tool_calls": [{"index": 0, "id": "c9", "function": {"name": "read_file", "arguments": '{"file_'}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'path": "notes.txt"}'}}]}),
            chunk({}, "tool_calls"),
        ]
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.bridge.server_port}/v1beta/models/x:streamGenerateContent?alt=sse",
            data=json.dumps({"contents": [{"role": "user", "parts": [{"text": "read"}]}]}).encode(),
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            events = [json.loads(line[6:]) for line in resp.read().decode().splitlines() if line.startswith("data: ")]
        self.assertTrue(FakeBackend.seen[0]["stream"])
        self.assertEqual(events[0]["candidates"][0]["content"]["parts"], [{"text": "Let me look."}])
        last = events[-1]["candidates"][0]
        self.assertEqual(last["finishReason"], "STOP")
        self.assertEqual(last["content"]["parts"], [{"functionCall": {"name": "read_file", "args": {"file_path": "notes.txt"}, "id": "c9"}}])

    def test_client_disconnect_is_not_reported_as_dead_model(self):
        """Verify abrupt client RST/BrokenPipe does not crash the bridge or poison subsequent requests.

        Args:
            None.

        Returns:
            None.
        """
        import socket as _socket

        FakeBackend.reply = {"choices": [{"finish_reason": "stop", "message": {"content": "x" * 200000}}]}
        body = json.dumps({"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}).encode()
        # Force an immediate TCP RST via SO_LINGER=0 to simulate a cancelled Gemini CLI process.
        with _socket.create_connection(("127.0.0.1", self.bridge.server_port)) as sock:
            sock.sendall(
                b"POST /v1beta/models/x:generateContent HTTP/1.1\r\nHost: x\r\nContent-Length: "
                + str(len(body)).encode() + b"\r\n\r\n" + body
            )
            sock.setsockopt(_socket.SOL_SOCKET, _socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")

        # The bridge must survive the vanished client and keep serving the next request normally.
        FakeBackend.reply = {"choices": [{"finish_reason": "stop", "message": {"content": "still here"}}]}
        out = self.post("/v1beta/models/x:generateContent", {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
        self.assertEqual(out["candidates"][0]["content"]["parts"][0]["text"], "still here")

    def test_backend_error_is_passed_through(self):
        """Verify HTTP 4xx/5xx errors from llama-server are passed through with their status code and detail.

        Args:
            None.

        Returns:
            None.
        """
        FakeBackend.status, FakeBackend.reply = 400, {"error": "request exceeds the available context size"}
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/v1beta/models/x:generateContent", {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
        self.assertEqual(ctx.exception.code, 400)
        self.assertIn("context size", json.loads(ctx.exception.read())["error"]["message"])

    def test_no_backend_gives_plain_bridge_notice(self):
        """Verify an unreachable backend returns a clear offline bridge notice instead of crashing.

        Args:
            None.

        Returns:
            None.
        """
        self.backend.shutdown()
        self.backend.server_close()
        out = self.post("/v1beta/models/x:generateContent", {"contents": [{"role": "user", "parts": [{"text": "status"}]}]})
        text = out["candidates"][0]["content"]["parts"][0]["text"]
        self.assertTrue(text.startswith("[bridge] No local model answered"))
        self.assertNotIn("Online", text)
        self.assertEqual(out["modelVersion"], "local-bridge-offline")
        # Restart a fresh server so tearDown can shut down a live instance cleanly.
        self.backend = HTTPServer(("127.0.0.1", 0), FakeBackend)
        threading.Thread(target=self.backend.serve_forever, daemon=True).start()

    def test_classifier_skips_the_model(self):
        """Verify Gemini CLI's complexity-router classifier is answered locally without calling the backend.

        Args:
            None.

        Returns:
            None.
        """
        out = self.post("/v1beta/models/x:generateContent", {"contents": [], "generationConfig": {
            "responseMimeType": "application/json", "responseJsonSchema": {"properties": {"complexity_score": {}}}}})
        self.assertEqual(json.loads(out["candidates"][0]["content"]["parts"][0]["text"])["complexity_score"], 1)
        self.assertEqual(FakeBackend.seen, [])

    def test_count_tokens_uses_model_template_and_tokenizer(self):
        """Verify countTokens delegates to llama-server /apply-template and /tokenize when available.

        Args:
            None.

        Returns:
            None.
        """
        FakeBackend.endpoints = {
            "/apply-template": lambda req: {"prompt": "<|im_start|>" + req["messages"][0]["content"] + "<|im_end|>"},
            "/tokenize": lambda req: {"tokens": list(range(len(req["content"]) // 3))},
        }
        count = self.post("/v1beta/models/x:countTokens", {"generateContentRequest": {
            "contents": [{"role": "user", "parts": [{"text": "y" * 300}]}],
            "tools": [{"functionDeclarations": [{"name": "read_file"}]}]}})
        self.assertEqual(FakeBackend.paths, ["/apply-template", "/tokenize"])
        self.assertEqual(FakeBackend.seen[0]["tools"][0]["function"]["name"], "read_file")
        self.assertEqual(count["totalTokens"], (300 + len("<|im_start|><|im_end|>")) // 3)

    def test_count_tokens_falls_back_to_estimate(self):
        """Verify countTokens falls back to a ~4 chars/token estimate when tokenizer routes return 404.

        Args:
            None.

        Returns:
            None.
        """
        # Simulate an older backend lacking /apply-template and /tokenize endpoints.
        FakeBackend.status, FakeBackend.reply = 404, {"error": "not found"}
        count = self.post("/v1beta/models/x:countTokens", {"contents": [{"parts": [{"text": "x" * 400}]}]})
        self.assertGreater(count["totalTokens"], 90)

    def test_no_thinking_sets_chat_template_kwargs(self):
        """Verify toggling no_thinking controls chat_template_kwargs.enable_thinking on backend requests.

        Args:
            None.

        Returns:
            None.
        """
        FakeBackend.reply = {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}
        body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
        # Shipped default is True; explicitly exercise both False and True configurations.
        self.bridge.RequestHandlerClass.no_thinking = False
        self.post("/v1beta/models/x:generateContent", body)
        self.assertNotIn("chat_template_kwargs", FakeBackend.seen[-1])
        self.bridge.RequestHandlerClass.no_thinking = True
        self.post("/v1beta/models/x:generateContent", body)
        self.assertEqual(FakeBackend.seen[-1]["chat_template_kwargs"], {"enable_thinking": False})

    def test_negative_and_malformed_content_length_return_400(self):
        """Verify negative and non-integer Content-Length headers are rejected with HTTP 400.

        Args:
            None.

        Returns:
            None.
        """
        import socket as _socket

        # Exercise both a negative length and a non-numeric header directly over TCP.
        for bad_length in (b"-5", b"not-a-number"):
            with _socket.create_connection(("127.0.0.1", self.bridge.server_port), timeout=5) as sock:
                raw_request = (
                    b"POST /v1beta/models/x:generateContent HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Length: " + bad_length + b"\r\n"
                    b"Connection: close\r\n\r\n"
                )
                sock.sendall(raw_request)
                response = sock.recv(4096).decode("utf-8", errors="replace")
            self.assertTrue(response.startswith("HTTP/1.0 400") or response.startswith("HTTP/1.1 400"))

    def test_admin_switch_upstream_requires_valid_token(self):
        """Verify POST /admin/switch_upstream returns HTTP 403 when X-Bridge-Admin-Token is missing or invalid.

        Args:
            None.

        Returns:
            None.
        """
        original_port = self.bridge.RequestHandlerClass.get_backend_port()
        url = f"http://127.0.0.1:{self.bridge.server_port}/admin/switch_upstream?port=19999"

        # Request with no admin token header must be rejected with 403 Forbidden.
        req_missing = urllib.request.Request(url, data=b"{}", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as ctx_missing:
            urllib.request.urlopen(req_missing, timeout=5)
        self.assertEqual(ctx_missing.exception.code, 403)

        # Request with an incorrect admin token header must also be rejected with 403 Forbidden.
        req_wrong = urllib.request.Request(
            url,
            data=b"{}",
            headers={"X-Bridge-Admin-Token": "wrong-token"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx_wrong:
            urllib.request.urlopen(req_wrong, timeout=5)
        self.assertEqual(ctx_wrong.exception.code, 403)

        # Upstream port must remain unchanged after rejected admin attempts.
        self.assertEqual(self.bridge.RequestHandlerClass.get_backend_port(), original_port)

    def test_admin_switch_upstream_succeeds_with_valid_token(self):
        """Verify POST /admin/switch_upstream returns HTTP 200 and updates the port with a valid admin token.

        Args:
            None.

        Returns:
            None.
        """
        valid_token = self.bridge.RequestHandlerClass.admin_token
        url = f"http://127.0.0.1:{self.bridge.server_port}/admin/switch_upstream?port=19999"
        req = urllib.request.Request(
            url,
            data=b"{}",
            headers={"X-Bridge-Admin-Token": valid_token},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            payload = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["current_port"], 19999)
        self.assertEqual(payload["backend_url"], "http://127.0.0.1:19999/v1/chat/completions")
        self.assertEqual(self.bridge.RequestHandlerClass.get_backend_port(), 19999)


if __name__ == "__main__":
    unittest.main()
