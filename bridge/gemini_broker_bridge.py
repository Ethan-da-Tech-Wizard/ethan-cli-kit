#!/usr/bin/env python3
"""Lightweight, zero-cloud bridge allowing Gemini CLI to speak to local GGUF models.

Translates Google Gemini API requests (/v1beta/models/...:generateContent)
into standard OpenAI /v1/chat/completions for local llama-server / ModelBroker,
including tool calling (A7-BRIDGE-TOOLS-003): Gemini functionDeclarations become
OpenAI tools, model tool_calls come back as Gemini functionCall parts, and
Gemini functionResponse parts go to the model as role "tool" messages.
The backend must run with --jinja (the broker's jinja=True) for tool calls.

Usage:
  python3 scripts/gemini_broker_bridge.py --backend-port 18190 --listen-port 18195

Then point Gemini CLI to this local bridge:
  export GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:18195"
  gemini -p "Hello from local model"
"""
import argparse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import json
from pathlib import Path
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import time

# ── Denial-of-Service Defense: In-Memory Token Bucket Rate Limiter ───────────
class TokenBucketLimiter:
    """Thread-safe token bucket rate limiter defending loopback brokers against flood/DoS."""
    def __init__(self, capacity: float = 60.0, refill_rate: float = 1.0) -> None:
        self.capacity = capacity
        self.refill_rate = refill_rate  # tokens per second (60 req/min)
        self.tokens = capacity
        self.last_update = time.monotonic()
        self.lock = threading.Lock()

    def allow_request(self, cost: float = 1.0) -> bool:
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_update
            self.last_update = now
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            if self.tokens >= cost:
                self.tokens -= cost
                return True
            return False

GLOBAL_RATE_LIMITER = TokenBucketLimiter(capacity=60.0, refill_rate=1.0)
MAX_REQUEST_BODY_SIZE = 15 * 1024 * 1024  # 15 MiB maximum payload protection against memory-exhaustion DoS

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import ethan_model_personality_registry as persona_registry
except ImportError:
    persona_registry = None

TOOL_MODES = {"AUTO": "auto", "ANY": "required", "NONE": "none"}
FINISH_REASONS = {"stop": "STOP", "tool_calls": "STOP", "function_call": "STOP", "length": "MAX_TOKENS",
                  "content_filter": "SAFETY"}


def to_json_schema(schema):
    """Gemini's OpenAPI-style schema (types like "OBJECT") to plain JSON Schema."""
    if isinstance(schema, list):
        return [to_json_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, str):
            out[key] = value.lower()
        elif key == "nullable":
            continue
        elif key == "properties" and isinstance(value, dict):
            out[key] = {name: to_json_schema(sub) for name, sub in value.items()}
        elif key in ("items", "anyOf", "oneOf", "allOf", "additionalProperties"):
            out[key] = to_json_schema(value)
        else:
            out[key] = value
    return out


def gemini_tools_to_openai(tools):
    """Gemini tools[].functionDeclarations to OpenAI tools."""
    out = []
    for tool in tools or []:
        for decl in tool.get("functionDeclarations") or tool.get("function_declarations") or []:
            params = decl.get("parametersJsonSchema") or to_json_schema(decl.get("parameters")) \
                or {"type": "object", "properties": {}}
            out.append({"type": "function", "function": {"name": decl["name"], "description": decl.get("description", ""),
                                                         "parameters": params}})
    return out


def tool_result_text(response):
    """Gemini functionResponse.response to the text a model reads; Gemini CLI wraps results as {"output": ...}."""
    if isinstance(response, dict) and set(response) == {"output"} and isinstance(response["output"], str):
        return response["output"]
    return json.dumps(response)


def gemini_to_openai(gemini_payload, prune_preamble=False, prune_tools=False, inject_sysadmin_persona=False):
    """Translate Gemini generateContent request body into OpenAI chat format."""
    messages = []

    # System instruction handling
    sys_inst = gemini_payload.get("systemInstruction") or gemini_payload.get("system_instruction")
    text = ""
    if sys_inst and "parts" in sys_inst:
        text = "".join(p.get("text", "") for p in sys_inst["parts"] if "text" in p)
        if text and prune_preamble and len(text) > 300:
            text = "You are a helpful local assistant in this project. Be concise, direct, and factual."

    if inject_sysadmin_persona and persona_registry is not None:
        text = persona_registry.build_combined_system_instruction(
            existing_system_text=text,
            compact=prune_preamble,
        )

    if text:
        messages.append({"role": "system", "content": text})

    # Conversation contents. Gemini may omit call ids, so calls get ids in order and responses match them by name.
    pending, counter = {}, 0
    for item in gemini_payload.get("contents", []):
        parts = item.get("parts", [])
        text = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        responses = [p["functionResponse"] for p in parts if "functionResponse" in p]
        if item.get("role") == "model":
            message = {"role": "assistant", "content": text}
            if calls:
                message["tool_calls"] = []
                for call in calls:
                    call_id = call.get("id") or f"call_{counter}"
                    counter += 1
                    pending.setdefault(call["name"], []).append(call_id)
                    message["tool_calls"].append({"id": call_id, "type": "function", "function": {
                        "name": call["name"], "arguments": json.dumps(call.get("args", {}))}})
            messages.append(message)
            continue
        for response in responses:
            ids = pending.get(response.get("name"), [])
            if response.get("id") in ids:
                ids.remove(response["id"])
                call_id = response["id"]
            else:
                call_id = response.get("id") or (ids.pop(0) if ids else f"call_{counter}")
            messages.append({"role": "tool", "tool_call_id": call_id,
                             "content": tool_result_text(response.get("response", {}))})
        if text or not responses:
            messages.append({"role": "user", "content": text})

    generation_config = gemini_payload.get("generationConfig", {})
    default_max_toks = 256 if sys.platform == "darwin" else 2048
    openai_payload = {
        "messages": messages,
        "temperature": generation_config.get("temperature", 0.7),
        "max_tokens": generation_config.get("maxOutputTokens", default_max_toks),
    }
    if "stopSequences" in generation_config:
        openai_payload["stop"] = generation_config["stopSequences"]
    if generation_config.get("responseMimeType") == "application/json":
        schema = generation_config.get("responseJsonSchema") or generation_config.get("responseSchema")
        openai_payload["response_format"] = {"type": "json_object"}
        if schema:
            openai_payload["response_format"]["schema"] = to_json_schema(schema)

    tools = gemini_tools_to_openai(gemini_payload.get("tools"))
    mode = ((gemini_payload.get("toolConfig") or {}).get("functionCallingConfig") or {}).get("mode", "AUTO")
    if tools and mode != "NONE" and not prune_tools:
        openai_payload["tools"] = tools
        openai_payload["tool_choice"] = TOOL_MODES.get(mode, "auto")

    return openai_payload


_TEXT_CALL_MARKERS = ("[", "{", "```", "<tool_call>")
_END_TOKENS = ("<end_of_turn>", "<|im_end|>", "<|endoftext|>", "</s>")


def rescue_text_tool_calls(text, tool_names):
    """Small models often write a tool call as text (bare/fenced JSON or <tool_call>) instead of a native call.
    Return [{"name", "arguments"}] only if the WHOLE text is such call(s) to a declared tool; else None."""
    if not text or not tool_names:
        return None
    body = text.strip()
    for tok in _END_TOKENS:
        body = body.replace(tok, "")
    body = body.strip()
    if body.startswith("<tool_call>"):
        body = body[len("<tool_call>"):].rsplit("</tool_call>", 1)[0].strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1] if "\n" in body else ""
        body = body.rsplit("```", 1)[0].strip()
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return None
    items = data if isinstance(data, list) else [data]
    calls = []
    for item in items:
        if not isinstance(item, dict):
            return None
        name = item.get("name")
        args = item.get("arguments", item.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        if not isinstance(args, dict):
            return None
        if name not in tool_names:
            continue  # a call to a tool Gemini never declared is dropped, never executed
        calls.append({"name": name, "arguments": args})
    return calls or None


def repair_call_args(name, args, tool_schemas):
    """Rename a wrongly-named argument to the declared one (e.g. path -> file_path) when it is unambiguous.
    Anything unclear is left as the model wrote it, so Gemini's own schema check rejects it."""
    schema = (tool_schemas or {}).get(name) or {}
    props = set((schema.get("properties") or {}).keys())
    required = set(schema.get("required") or [])
    if not props or not isinstance(args, dict):
        return args
    unknown = [k for k in args if k not in props]
    missing = [k for k in required if k not in args]
    fixed = dict(args)
    for key in list(unknown):
        match = [m for m in missing if m.endswith("_" + key) or key.endswith("_" + m) or m == key]
        if len(match) == 1 or (len(unknown) == 1 and len(missing) == 1 and not match):
            target = match[0] if match else missing[0]
            fixed[target] = fixed.pop(key)
            missing.remove(target)
            unknown.remove(key)
    return fixed


def declared_tool_schemas(openai_req):
    return {t.get("function", {}).get("name"): t.get("function", {}).get("parameters") or {}
            for t in (openai_req.get("tools") or [])}


def declared_tool_names(openai_req):
    return {t.get("function", {}).get("name") for t in (openai_req.get("tools") or [])} - {None}


def openai_to_gemini(openai_response, model_name="local-model", tool_names=None, tool_schemas=None):
    """Translate OpenAI chat completion result back into Gemini candidate format."""
    choices = openai_response.get("choices", [])
    if not choices:
        return {"candidates": []}

    first = choices[0]
    message = first.get("message", {})
    parts = [{"text": message["content"]}] if message.get("content") else []
    tool_calls = message.get("tool_calls") or []
    if not tool_calls and tool_names:
        rescued = rescue_text_tool_calls(message.get("content"), tool_names)
        if rescued:
            parts = []
            tool_calls = [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in rescued]
    for call in tool_calls:
        fn = call.get("function", {})
        args = fn.get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = None
        if not isinstance(args, dict):
            parts.append({"text": f"[bridge] the local model made a malformed call to {fn.get('name')}: "
                                  f"{str(fn.get('arguments'))[:200]}"})
            continue
        part = {"functionCall": {"name": fn.get("name"), "args": repair_call_args(fn.get("name"), args, tool_schemas)}}
        if call.get("id"):
            part["functionCall"]["id"] = call["id"]
        parts.append(part)

    result = {
        "candidates": [
            {
                "content": {
                    "parts": parts or [{"text": ""}],
                    "role": "model"
                },
                "finishReason": FINISH_REASONS.get(first.get("finish_reason") or "stop", "OTHER"),
                "index": 0
            }
        ],
        "modelVersion": model_name
    }
    usage = openai_response.get("usage")
    if usage:
        result["usageMetadata"] = {"promptTokenCount": usage.get("prompt_tokens", 0),
                                   "candidatesTokenCount": usage.get("completion_tokens", 0),
                                   "totalTokenCount": usage.get("total_tokens", 0)}
    return result


def is_router_classifier(gemini_payload):
    """Gemini CLI's model-routing classifier: the bridge answers it itself, since one local model serves all routes."""
    config = gemini_payload.get("generationConfig", {})
    schema = config.get("responseJsonSchema") or config.get("responseSchema")
    return config.get("responseMimeType") == "application/json" and "complexity_score" in json.dumps(schema or {})


def text_reply(text, model_name):
    return {"candidates": [{"content": {"parts": [{"text": text}], "role": "model"}, "finishReason": "STOP", "index": 0}],
            "modelVersion": model_name}


class GeminiBridgeHandler(BaseHTTPRequestHandler):
    backend_port = 18190
    backend_url = f"http://127.0.0.1:{backend_port}/v1/chat/completions"
    _upstream_lock = threading.Lock()
    api_key = "local-key"
    timeout = 300
    prune_preamble = False
    prune_tools = False
    inject_sysadmin_persona = True
    # Hybrid-thinking models (Qwen3.x) can end a tool turn with reasoning only: no answer, no call (A7-BRIDGE-TOOLS-003
    # follow-up). no_thinking asks the chat template to skip the hidden reasoning channel.
    no_thinking = True

    @classmethod
    def set_backend_port(cls, port: int):
        with cls._upstream_lock:
            cls.backend_port = int(port)
            cls.backend_url = f"http://127.0.0.1:{cls.backend_port}/v1/chat/completions"

    @classmethod
    def get_backend_port(cls) -> int:
        with cls._upstream_lock:
            return cls.backend_port

    @classmethod
    def get_backend_url(cls) -> str:
        with cls._upstream_lock:
            return cls.backend_url

    def setup(self):
        super().setup()
        try:
            self.request.settimeout(30.0)
        except Exception:
            pass

    def send_json(self, status, payload, stream=False):
        if stream:
            body = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
            content_type = "text/event-stream"
        else:
            body = json.dumps(payload).encode("utf-8")
            content_type = "application/json"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        """Handle health check or model discovery."""
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/admin/upstream", "/admin/upstream/"):
            self.send_json(200, {
                "status": "ok",
                "current_port": self.get_backend_port(),
                "backend_url": self.get_backend_url(),
            })
            return
        if self.path.startswith("/v1beta/models"):
            if self.path in ("/v1beta/models", "/v1beta/models/"):
                models_list = [
                    {"name": "models/gemini-2.0-flash", "displayName": "Local Model", "supportedGenerationMethods": ["generateContent", "countTokens"]},
                    {"name": "models/gemini-1.5-pro", "displayName": "Local Model", "supportedGenerationMethods": ["generateContent", "countTokens"]}
                ]
                if persona_registry is not None:
                    for key, spec in persona_registry.MODEL_PERSONALITY_CATALOG.items():
                        models_list.append({
                            "name": f"models/kit-{key}",
                            "displayName": f"{spec['display_name']} [{spec['adapter_name']}]",
                            "supportedGenerationMethods": ["generateContent", "countTokens"],
                        })
                data = {"models": models_list}
            else:
                model_name = self.path.split("?")[0].replace("/v1beta/", "")
                data = {
                    "name": model_name,
                    "displayName": "Local Model",
                    "supportedGenerationMethods": ["generateContent", "countTokens"]
                }
            self.send_json(200, data)
            return
        if self.path in ("/tools", "/tools/", "/v1beta/tools", "/v1beta/tools/"):
            tools_catalog = []
            self.send_json(200, {"status": "ok", "total_tools": len(tools_catalog), "tools": tools_catalog})
            return
        status_payload = {
            "status": "gemini-local-bridge-ready",
            "backend_port": self.get_backend_port(),
            "backend_url": self.get_backend_url(),
        }
        if persona_registry is not None:
            prof = persona_registry.get_active_profile()
            status_payload["active_profile"] = prof["active_key"]
            status_payload["sysadmin_title"] = prof["sysadmin_title"]
            status_payload["adapter_name"] = prof["adapter_name"]
            status_payload["model_gguf"] = prof["model_gguf"]
        self.send_json(200, status_payload)

    def do_POST(self):
        """Translate generateContent/streamGenerateContent call to backend and return Gemini response."""
        # DoS Defense: Check token bucket rate limiter
        if not GLOBAL_RATE_LIMITER.allow_request():
            self.send_json(429, {
                "error": {
                    "code": 429,
                    "message": "Too Many Requests: Rate limit exceeded on local loopback bridge. Throttling DoS flood.",
                    "status": "RESOURCE_EXHAUSTED",
                }
            })
            return

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length > MAX_REQUEST_BODY_SIZE:
            self.send_json(413, {
                "error": {
                    "code": 413,
                    "message": f"Payload Too Large: maximum allowed body size is {MAX_REQUEST_BODY_SIZE // (1024*1024)}MB",
                    "status": "RESOURCE_EXHAUSTED",
                }
            })
            return
        raw_body = self.rfile.read(content_length)
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path in ("/admin/switch_upstream", "/admin/switch_upstream/"):
            query_params = urllib.parse.parse_qs(parsed.query)
            target_port = None
            if "port" in query_params and query_params["port"]:
                try:
                    target_port = int(query_params["port"][0])
                except (ValueError, TypeError):
                    target_port = None
            if target_port is None and raw_body:
                try:
                    body_json = json.loads(raw_body.decode("utf-8"))
                    if "port" in body_json:
                        target_port = int(body_json["port"])
                except Exception:
                    pass
            if not target_port or not (1 <= target_port <= 65535):
                self.send_json(400, {
                    "error": {
                        "code": 400,
                        "message": "Valid target 'port' (1-65535) is required as query param ?port=<port> or JSON body {'port': <port>}",
                        "status": "INVALID_ARGUMENT",
                    }
                })
                return

            prev_port = self.get_backend_port()
            self.set_backend_port(target_port)
            new_port = self.get_backend_port()
            new_url = self.get_backend_url()
            self.send_json(200, {
                "status": "ok",
                "message": f"Successfully switched upstream backend to port {new_port}",
                "previous_port": prev_port,
                "current_port": new_port,
                "backend_url": new_url,
            })
            return

        try:
            gemini_req = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except json.JSONDecodeError:
            self.send_json(400, {"error": {"code": 400, "message": "invalid JSON", "status": "INVALID_ARGUMENT"}})
            return

        if "countTokens" in self.path:
            self.send_json(200, {"totalTokens": self.count_tokens(gemini_req)})
            return

        stream = "streamGenerateContent" in self.path or "alt=sse" in self.path
        if is_router_classifier(gemini_req):
            json_text = json.dumps({"complexity_score": 1, "complexity_reasoning": "fixed local bridge reply (no model call)"})
            self.send_json(200, text_reply(json_text, "local-bridge"), stream)
            return

        # Intercept `/models` and `/model <name>` commands inside Ethan CLI chat
        if persona_registry is not None:
            user_text = persona_registry.extract_last_user_text(gemini_req)
            models_reply = persona_registry.intercept_models_command(user_text)
            if models_reply is not None:
                self.send_json(200, text_reply(models_reply, "ethan-models-registry"), stream)
                return

        openai_req = gemini_to_openai(
            gemini_req,
            prune_preamble=self.prune_preamble,
            prune_tools=self.prune_tools,
            inject_sysadmin_persona=self.inject_sysadmin_persona,
        )
        openai_req["model"] = "local"
        tool_names = declared_tool_names(openai_req)
        tool_schemas = declared_tool_schemas(openai_req)
        if self.no_thinking or openai_req.get("tools"):
            openai_req["chat_template_kwargs"] = {"enable_thinking": False}
        if stream:
            openai_req["stream"] = True

        target_backend_url = self.get_backend_url()
        req = urllib.request.Request(
            target_backend_url,
            data=json.dumps(openai_req).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                content_type = resp.headers.get("Content-Type", "")
                if stream and content_type.startswith("text/event-stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    calls = {}  # streamed tool calls arrive in pieces by index; sent whole at the finish chunk
                    held = ""  # text that might be a tool call written as text; held until the finish chunk
                    sent_text = False
                    for line in resp:
                        line_str = line.decode("utf-8", "replace").strip()
                        if not line_str or line_str.startswith(":"):
                            continue
                        if line_str == "data: [DONE]":
                            break
                        if line_str.startswith("data: "):
                            try:
                                chunk = json.loads(line_str[6:].strip())
                            except json.JSONDecodeError:
                                continue
                            choices = chunk.get("choices", [])
                            if not choices:
                                continue
                            first = choices[0]
                            delta = first.get("delta", {})
                            content = delta.get("content")
                            finish = first.get("finish_reason")
                            for piece in delta.get("tool_calls") or []:
                                call = calls.setdefault(piece.get("index", 0), {"id": None, "name": "", "arguments": ""})
                                fn = piece.get("function") or {}
                                call["id"] = piece.get("id") or call["id"]
                                call["name"] += fn.get("name") or ""
                                call["arguments"] += fn.get("arguments") or ""
                            if content and tool_names and not sent_text and (
                                    held or content.lstrip().startswith(_TEXT_CALL_MARKERS)):
                                held += content
                                content = None
                            elif content:
                                sent_text = True
                            if content:
                                gemini_chunk = {
                                    "candidates": [{
                                        "content": {"parts": [{"text": content}], "role": "model"},
                                        "index": 0
                                    }]
                                }
                                self.wfile.write(f"data: {json.dumps(gemini_chunk)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            if finish:
                                message = {"tool_calls": [{"id": c["id"], "function": {"name": c["name"], "arguments": c["arguments"]}}
                                                          for _, c in sorted(calls.items())]}
                                if held:
                                    message["content"] = held  # replayed as text unless it is a text-form tool call
                                parts = openai_to_gemini({"choices": [{"message": message}]},
                                                         tool_names=tool_names, tool_schemas=tool_schemas)["candidates"][0]["content"]["parts"]
                                gemini_chunk = {
                                    "candidates": [{
                                        "content": {"parts": parts, "role": "model"},
                                        "finishReason": FINISH_REASONS.get(finish, "STOP"),
                                        "index": 0
                                    }]
                                }
                                self.wfile.write(f"data: {json.dumps(gemini_chunk)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                else:
                    self.send_json(200, openai_to_gemini(json.loads(resp.read().decode("utf-8")), tool_names=tool_names, tool_schemas=tool_schemas), stream)
        except urllib.error.HTTPError as exc:
            # The backend answered with an error (e.g. prompt larger than its context): pass it through truthfully.
            detail = exc.read().decode("utf-8", "replace")[:1000]
            self.send_json(exc.code, {"error": {"code": exc.code, "message": f"local backend error: {detail}",
                                                "status": "FAILED_PRECONDITION" if exc.code < 500 else "UNAVAILABLE"}})
        except BrokenPipeError:
            raise  # writing to the client failed: Gemini disconnected; handled in handle_one_request
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            # No model is listening (or it timed out). Say so plainly; never imitate a model or report status.
            reason = getattr(exc, "reason", exc)
            self.send_json(200, text_reply(f"[bridge] No local model answered at {target_backend_url} ({reason}). "
                                           "Nothing was sent to a model. Start one through the broker and retry.",
                                           "local-bridge-offline"), stream)

    def count_tokens(self, gemini_req):
        """Exact count from the model's own chat template and tokenizer (llama-server /apply-template + /tokenize).

        Gemini may wrap the request as {"generateContentRequest": {...}}. Any failure falls back to an estimate of
        about 4 characters per token, so countTokens never blocks a session.
        """
        payload = gemini_req.get("generateContentRequest") or gemini_req
        base = self.get_backend_url().rsplit("/v1/", 1)[0]

        def call(path, data):
            req = urllib.request.Request(base + path, data=json.dumps(data).encode("utf-8"),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            openai_req = gemini_to_openai(payload)
            body = {"messages": openai_req["messages"]}
            if openai_req.get("tools"):
                body["tools"] = openai_req["tools"]
            prompt = call("/apply-template", body)["prompt"]
            return max(1, len(call("/tokenize", {"content": prompt})["tokens"]))
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, KeyError, TypeError):
            return max(1, len(json.dumps(payload.get("contents", []))) // 4)

    def handle_one_request(self):
        # Gemini CLI went away mid-reply (cancelled, or its own timeout). There is nobody left to answer; stop
        # quietly. Without this, the generic ConnectionError branch above mistook the dead client for a dead model.
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def log_message(self, format, *args):
        # Quiet standard output unless debugging
        pass


def run_bridge(listen_port=18195, backend_port=18190, api_key="local-key", prune_preamble=True, prune_tools=False,
               no_thinking=True):
    GeminiBridgeHandler.set_backend_port(backend_port)
    GeminiBridgeHandler.api_key = api_key
    GeminiBridgeHandler.prune_preamble = prune_preamble
    GeminiBridgeHandler.prune_tools = prune_tools
    GeminiBridgeHandler.no_thinking = no_thinking
    server = ThreadingHTTPServer(("127.0.0.1", listen_port), GeminiBridgeHandler)
    print(f"Gemini-to-Broker bridge listening on http://127.0.0.1:{listen_port} -> backend http://127.0.0.1:{backend_port} "
          f"(prune_preamble={prune_preamble}, prune_tools={prune_tools})")
    server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Bridge Gemini CLI to local model broker")
    p.add_argument("--listen-port", type=int, default=18195)
    p.add_argument("--backend-port", type=int, default=18190)
    p.add_argument("--api-key", default="local-key")
    p.add_argument("--prune-preamble", action="store_true", default=True, help="Prune massive system prompt for low-resource CPU latency")
    p.add_argument("--prune-tools", action="store_true", help="Do not forward tool schemas to backend (pure chat mode)")
    p.add_argument("--mac-cpu", action="store_true", help="Enable both --prune-preamble and --prune-tools for Mac CPU")
    p.add_argument("--no-thinking", action="store_true", default=True, help="Disable hybrid-thinking (Qwen3.x) reasoning channel")
    args = p.parse_args()
    prune_preamble = bool(args.prune_preamble or args.mac_cpu)
    prune_tools = bool(args.prune_tools or args.mac_cpu)
    try:
        run_bridge(args.listen_port, args.backend_port, args.api_key, prune_preamble=prune_preamble, prune_tools=prune_tools,
                   no_thinking=bool(args.no_thinking))
    except KeyboardInterrupt:
        sys.exit(0)
