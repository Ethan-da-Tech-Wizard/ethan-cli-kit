#!/usr/bin/env python3
# PROGRAM:       gemini_broker_bridge.py — Local Gemini-to-OpenAI protocol translation bridge.
# PROGRAMMER:    Ethan CLI Kit Contributors
# LAST MODIFIED: 2026-12-04
# PURPOSE:       Translates Gemini CLI API requests to a local OpenAI-compatible llama-server on loopback.

"""Lightweight, zero-cloud bridge allowing Gemini CLI to speak to local GGUF models.

Translates Google Gemini API requests (``/v1beta/models/...:generateContent`` and
``:streamGenerateContent``) into standard OpenAI ``/v1/chat/completions`` calls for
a local ``llama-server`` or model broker running on loopback (``127.0.0.1``).

Supported capabilities include:
- Bidirectional tool calling: Gemini ``functionDeclarations`` map to OpenAI ``tools``,
  model ``tool_calls`` map back to Gemini ``functionCall`` parts, and Gemini
  ``functionResponse`` parts are forwarded as ``role: "tool"`` messages.
- Small-model tool-call rescue and unambiguous argument-name repair.
- Exact token counting via ``/apply-template`` + ``/tokenize`` with safe fallback.
- Loopback DoS defense via an in-memory token bucket limiter and body size cap.

The backend must run with ``--jinja`` enabled for native tool-call formatting.

Usage:
    python3 bridge/gemini_broker_bridge.py --backend-port 18190 --listen-port 18195

Then point Gemini CLI to the local bridge:
    export GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:18195"
    gemini -p "Hello from local model"
"""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


# ── Denial-of-Service Defense: In-Memory Token Bucket Rate Limiter ───────────
class TokenBucketLimiter:
    """Thread-safe token bucket rate limiter defending loopback brokers against flood/DoS.

    Uses a monotonic clock so system wall-clock jumps (NTP adjustments or suspend/resume)
    never grant spurious token bursts or stall request admission.
    """

    def __init__(self, capacity: float = 60.0, refill_rate: float = 1.0) -> None:
        """Initialize the token bucket with a burst capacity and steady refill rate.

        Args:
            capacity: Maximum number of tokens available for short bursts (default: 60.0).
            refill_rate: Sustained token replenishment rate per second (default: 1.0 = 60 req/min).

        Returns:
            None.
        """
        self.capacity = capacity
        self.refill_rate = refill_rate  # tokens per second (60 req/min)
        self.tokens = capacity
        self.last_update = time.monotonic()
        self.lock = threading.Lock()

    def allow_request(self, cost: float = 1.0) -> bool:
        """Consume ``cost`` tokens if available and report whether the request may proceed.

        Args:
            cost: Token cost deducted for this request (default: 1.0).

        Returns:
            bool: ``True`` if sufficient tokens were available and deducted; ``False`` otherwise.
        """
        # Synchronize token accounting across concurrent ThreadingHTTPServer worker threads.
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_update
            self.last_update = now
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            if self.tokens >= cost:
                self.tokens -= cost
                return True
            return False


# Shared rate limiter and payload cap to guard local RAM against runaway client loops.
GLOBAL_RATE_LIMITER = TokenBucketLimiter(capacity=60.0, refill_rate=1.0)
MAX_REQUEST_BODY_SIZE = 15 * 1024 * 1024  # 15 MiB maximum payload protection against memory-exhaustion DoS
# Per-process secret guarding /admin/switch_upstream against browser CSRF and unauthorized local callers.
DEFAULT_ADMIN_TOKEN = os.environ.get("ETHAN_BRIDGE_ADMIN_TOKEN") or secrets.token_urlsafe(24)

# Optional personality registry extension; bridge operates standalone when absent.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import ethan_model_personality_registry as persona_registry
except ImportError:
    persona_registry = None

# Protocol mapping tables between Gemini API enums and OpenAI chat-completions values.
TOOL_MODES = {"AUTO": "auto", "ANY": "required", "NONE": "none"}
FINISH_REASONS = {
    "stop": "STOP",
    "tool_calls": "STOP",
    "function_call": "STOP",
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
}


def to_json_schema(schema):
    """Convert Gemini's OpenAPI-style schema (e.g. uppercase ``"OBJECT"``) to plain JSON Schema.

    Args:
        schema: A Gemini schema dict, list of schemas, or scalar value.

    Returns:
        The normalized JSON Schema structure with lowercase ``type`` fields and
        unsupported OpenAPI ``nullable`` keys stripped.
    """
    # Recurse into lists (such as anyOf/oneOf branches) before inspecting dict keys.
    if isinstance(schema, list):
        return [to_json_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema

    out = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, str):
            # llama.cpp grammar compilation expects standard lowercase JSON Schema types.
            out[key] = value.lower()
        elif key == "nullable":
            # OpenAPI 3.0 nullable flags are rejected by strict JSON Schema validators.
            continue
        elif key == "properties" and isinstance(value, dict):
            out[key] = {name: to_json_schema(sub) for name, sub in value.items()}
        elif key in ("items", "anyOf", "oneOf", "allOf", "additionalProperties"):
            out[key] = to_json_schema(value)
        else:
            out[key] = value
    return out


def gemini_tools_to_openai(tools):
    """Translate Gemini ``tools[].functionDeclarations`` entries into OpenAI ``tools`` definitions.

    Args:
        tools (list | None): Gemini request ``tools`` array containing function declarations.

    Returns:
        list[dict]: OpenAI-compatible function tool descriptors ready for ``/v1/chat/completions``.
    """
    out = []
    for tool in tools or []:
        # Accept both camelCase (REST JSON) and snake_case (SDK protobuf) declaration keys.
        for decl in tool.get("functionDeclarations") or tool.get("function_declarations") or []:
            params = (
                decl.get("parametersJsonSchema")
                or to_json_schema(decl.get("parameters"))
                or {"type": "object", "properties": {}}
            )
            out.append({
                "type": "function",
                "function": {
                    "name": decl["name"],
                    "description": decl.get("description", ""),
                    "parameters": params,
                },
            })
    return out


def tool_result_text(response):
    """Normalize a Gemini ``functionResponse.response`` payload into plain text for the model.

    Gemini CLI commonly wraps tool stdout inside ``{"output": "..."}``; unwrapping that
    single-key envelope avoids wasting context tokens on redundant JSON escaping.

    Args:
        response: The ``response`` object from a Gemini ``functionResponse`` part.

    Returns:
        str: Unwrapped output string when the payload is ``{"output": str}``, else JSON text.
    """
    if isinstance(response, dict) and set(response) == {"output"} and isinstance(response["output"], str):
        return response["output"]
    return json.dumps(response)


def gemini_to_openai(gemini_payload, prune_preamble=False, prune_tools=False, inject_sysadmin_persona=False):
    """Translate a Gemini ``generateContent`` request body into an OpenAI chat-completions payload.

    Args:
        gemini_payload (dict): Incoming Gemini API request dictionary.
        prune_preamble (bool): When ``True``, replace oversized (>300 char) system prompts
            with a concise local-assistant prompt to cut prefill latency on modest hardware.
        prune_tools (bool): When ``True``, omit tool schemas from the backend request (pure chat mode).
        inject_sysadmin_persona (bool): When ``True`` and ``persona_registry`` is installed,
            prepend the active local persona instruction.

    Returns:
        dict: OpenAI ``/v1/chat/completions`` request body.
    """
    messages = []

    # Step 1: Extract and optionally compact the Gemini system instruction.
    sys_inst = gemini_payload.get("systemInstruction") or gemini_payload.get("system_instruction")
    text = ""
    if sys_inst and "parts" in sys_inst:
        text = "".join(p.get("text", "") for p in sys_inst["parts"] if "text" in p)
        # Gemini CLI sends a multi-kilobyte cloud preamble; pruning saves hundreds of prefill tokens.
        if text and prune_preamble and len(text) > 300:
            text = "You are a helpful local assistant in this project. Be concise, direct, and factual."

    if inject_sysadmin_persona and persona_registry is not None:
        text = persona_registry.build_combined_system_instruction(
            existing_system_text=text,
            compact=prune_preamble,
        )

    if text:
        messages.append({"role": "system", "content": text})

    # Step 2: Convert conversation turns while pairing synthetic tool_call IDs in FIFO order.
    # Gemini may omit call IDs, so calls receive sequential IDs and responses match them by name.
    pending, counter = {}, 0
    for item in gemini_payload.get("contents", []):
        parts = item.get("parts", [])
        # Strip hidden "thought" parts so internal reasoning never leaks back as assistant text.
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
                    message["tool_calls"].append({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call.get("args", {})),
                        },
                    })
            messages.append(message)
            continue

        # Emit each tool response as its own OpenAI role="tool" message matched to its call ID.
        for response in responses:
            ids = pending.get(response.get("name"), [])
            if response.get("id") in ids:
                ids.remove(response["id"])
                call_id = response["id"]
            else:
                call_id = response.get("id") or (ids.pop(0) if ids else f"call_{counter}")
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": tool_result_text(response.get("response", {})),
            })

        # Preserve empty user turns only when there were no tool responses in the same turn.
        if text or not responses:
            messages.append({"role": "user", "content": text})

    # Step 3: Map generation parameters; use a conservative token cap on macOS CPU hosts.
    generation_config = gemini_payload.get("generationConfig", {})
    default_max_toks = 256 if sys.platform == "darwin" else 2048
    openai_payload = {
        "messages": messages,
        "temperature": generation_config.get("temperature", 0.7),
        "max_tokens": generation_config.get("maxOutputTokens", default_max_toks),
    }
    if "stopSequences" in generation_config:
        openai_payload["stop"] = generation_config["stopSequences"]

    # Step 4: Forward structured JSON output mode and optional schema constraint.
    if generation_config.get("responseMimeType") == "application/json":
        schema = generation_config.get("responseJsonSchema") or generation_config.get("responseSchema")
        openai_payload["response_format"] = {"type": "json_object"}
        if schema:
            openai_payload["response_format"]["schema"] = to_json_schema(schema)

    # Step 5: Attach OpenAI tools unless disabled by caller mode ("NONE") or --prune-tools.
    tools = gemini_tools_to_openai(gemini_payload.get("tools"))
    mode = ((gemini_payload.get("toolConfig") or {}).get("functionCallingConfig") or {}).get("mode", "AUTO")
    if tools and mode != "NONE" and not prune_tools:
        openai_payload["tools"] = tools
        openai_payload["tool_choice"] = TOOL_MODES.get(mode, "auto")

    return openai_payload


# Heuristics for detecting and cleaning small-model text-encoded tool calls.
_TEXT_CALL_MARKERS = ("[", "{", "```", "<tool_call>")
_END_TOKENS = ("<end_of_turn>", "<|im_end|>", "<|endoftext|>", "</s>")


def rescue_text_tool_calls(text, tool_names):
    """Extract tool calls when a small model writes them as plain text instead of native tool_calls.

    Supports bare JSON, fenced Markdown JSON blocks, and ``<tool_call>...</tool_call>``
    wrappers. Returns parsed calls only if the entire text consists of valid call object(s)
    referencing declared tool names; otherwise returns ``None`` so normal prose is untouched.

    Args:
        text (str | None): Raw assistant content string produced by the local model.
        tool_names (set[str] | None): Set of tool names explicitly declared in the request.

    Returns:
        list[dict] | None: List of ``{"name": str, "arguments": dict}`` dicts, or ``None``.
    """
    if not text or not tool_names:
        return None

    # Strip trailing model stop tokens that occasionally leak into raw content output.
    body = text.strip()
    for tok in _END_TOKENS:
        body = body.replace(tok, "")
    body = body.strip()

    # Unwrap XML-style <tool_call> tags or Markdown code fences around the JSON payload.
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
            # Drop hallucinated tool names never declared by Gemini CLI to prevent unsafe dispatch.
            continue
        calls.append({"name": name, "arguments": args})
    return calls or None


def repair_call_args(name, args, tool_schemas):
    """Rename a wrongly-named tool argument to the declared parameter when unambiguous.

    For example, smaller local models frequently emit ``path`` when a tool schema requires
    ``file_path``. Ambiguous mismatches are left untouched so Gemini CLI's own schema
    validation rejects them transparently.

    Args:
        name (str): Name of the tool being called.
        args (dict): Parsed argument dictionary emitted by the model.
        tool_schemas (dict | None): Mapping of tool name to its JSON Schema parameter dict.

    Returns:
        dict: Repaired argument dictionary (or the original ``args`` if no safe rename applies).
    """
    schema = (tool_schemas or {}).get(name) or {}
    props = set((schema.get("properties") or {}).keys())
    required = set(schema.get("required") or [])
    if not props or not isinstance(args, dict):
        return args

    unknown = [k for k in args if k not in props]
    missing = [k for k in required if k not in args]
    fixed = dict(args)

    # Only rename when a single suffix match exists or exactly one unknown maps to one missing key.
    for key in list(unknown):
        match = [m for m in missing if m.endswith("_" + key) or key.endswith("_" + m) or m == key]
        if len(match) == 1 or (len(unknown) == 1 and len(missing) == 1 and not match):
            target = match[0] if match else missing[0]
            fixed[target] = fixed.pop(key)
            missing.remove(target)
            unknown.remove(key)
    return fixed


def declared_tool_schemas(openai_req):
    """Build a mapping from declared tool name to its JSON Schema parameters dict.

    Args:
        openai_req (dict): OpenAI chat-completions request payload.

    Returns:
        dict[str, dict]: Map of ``tool_name -> parameters_schema``.
    """
    return {
        t.get("function", {}).get("name"): t.get("function", {}).get("parameters") or {}
        for t in (openai_req.get("tools") or [])
    }


def declared_tool_names(openai_req):
    """Extract the set of non-null tool names declared in an OpenAI request payload.

    Args:
        openai_req (dict): OpenAI chat-completions request payload.

    Returns:
        set[str]: Declared function names available for tool-call validation and rescue.
    """
    return {t.get("function", {}).get("name") for t in (openai_req.get("tools") or [])} - {None}


def openai_to_gemini(openai_response, model_name="local-model", tool_names=None, tool_schemas=None):
    """Translate an OpenAI chat-completions response back into Gemini candidate format.

    Args:
        openai_response (dict): Parsed JSON response from ``llama-server``.
        model_name (str): Model version label echoed in ``modelVersion`` (default: ``"local-model"``).
        tool_names (set[str] | None): Declared tool names used for text-call rescue.
        tool_schemas (dict | None): Declared tool schemas used for unambiguous argument repair.

    Returns:
        dict: Gemini ``generateContent`` response payload with ``candidates`` and optional ``usageMetadata``.
    """
    choices = openai_response.get("choices", [])
    if not choices:
        return {"candidates": []}

    first = choices[0]
    message = first.get("message", {})
    parts = [{"text": message["content"]}] if message.get("content") else []
    tool_calls = message.get("tool_calls") or []

    # Fall back to rescuing JSON tool calls emitted in content text if native tool_calls is empty.
    if not tool_calls and tool_names:
        rescued = rescue_text_tool_calls(message.get("content"), tool_names)
        if rescued:
            parts = []
            tool_calls = [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in rescued]

    # Convert each OpenAI tool call into a Gemini functionCall part, guarding against malformed JSON.
    for call in tool_calls:
        fn = call.get("function", {})
        args = fn.get("arguments") or "{}"
        # OpenAI returns arguments as a JSON-encoded string; rescued calls pass a dict directly.
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = None
        if not isinstance(args, dict):
            # Surface malformed tool JSON as readable text rather than crashing the Gemini CLI session.
            parts.append({
                "text": (
                    f"[bridge] the local model made a malformed call to {fn.get('name')}: "
                    f"{str(fn.get('arguments'))[:200]}"
                )
            })
            continue
        part = {
            "functionCall": {
                "name": fn.get("name"),
                "args": repair_call_args(fn.get("name"), args, tool_schemas),
            }
        }
        if call.get("id"):
            part["functionCall"]["id"] = call["id"]
        parts.append(part)

    result = {
        "candidates": [
            {
                "content": {
                    # Gemini CLI requires at least one part in every candidate content object.
                    "parts": parts or [{"text": ""}],
                    "role": "model",
                },
                "finishReason": FINISH_REASONS.get(first.get("finish_reason") or "stop", "OTHER"),
                "index": 0,
            }
        ],
        "modelVersion": model_name,
    }

    # Propagate token accounting when the local backend reports usage statistics.
    usage = openai_response.get("usage")
    if usage:
        result["usageMetadata"] = {
            "promptTokenCount": usage.get("prompt_tokens", 0),
            "candidatesTokenCount": usage.get("completion_tokens", 0),
            "totalTokenCount": usage.get("total_tokens", 0),
        }
    return result


def is_router_classifier(gemini_payload):
    """Detect Gemini CLI's internal complexity-routing classifier request.

    Because this bridge always routes to a single local model, answering the classifier
    directly saves a full local inference round-trip on every prompt.

    Args:
        gemini_payload (dict): Incoming Gemini API request dictionary.

    Returns:
        bool: ``True`` if the payload requests a JSON complexity-score classification.
    """
    config = gemini_payload.get("generationConfig", {})
    schema = config.get("responseJsonSchema") or config.get("responseSchema")
    return config.get("responseMimeType") == "application/json" and "complexity_score" in json.dumps(schema or {})


def text_reply(text, model_name):
    """Construct a minimal single-candidate Gemini text response payload.

    Args:
        text (str): Plain-text message content to return to Gemini CLI.
        model_name (str): Identifier placed in the ``modelVersion`` field.

    Returns:
        dict: Gemini-formatted response containing a single ``STOP`` candidate.
    """
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": text}], "role": "model"},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "modelVersion": model_name,
    }


class GeminiBridgeHandler(BaseHTTPRequestHandler):
    """HTTP request handler translating Gemini CLI endpoints to a local OpenAI-compatible backend.

    Supports model discovery (``GET /v1beta/models``), health/admin upstream switching,
    token counting (``:countTokens``), non-streaming ``:generateContent``, and SSE
    streaming ``:streamGenerateContent`` with live tool-call reassembly.
    """

    backend_port = 18190
    backend_url = f"http://127.0.0.1:{backend_port}/v1/chat/completions"
    _upstream_lock = threading.Lock()
    admin_token = DEFAULT_ADMIN_TOKEN
    api_key = "local-key"
    timeout = 300
    prune_preamble = False
    prune_tools = False
    inject_sysadmin_persona = True
    # Hybrid-thinking models (Qwen3.x) can end a tool turn with reasoning only (no answer, no call).
    # Setting no_thinking asks the chat template to disable the hidden reasoning channel.
    no_thinking = True

    @classmethod
    def set_backend_port(cls, port: int):
        """Thread-safely update the loopback backend port and derived completions URL.

        Args:
            port (int): TCP port number where the local OpenAI-compatible backend listens.

        Returns:
            None.
        """
        with cls._upstream_lock:
            cls.backend_port = int(port)
            cls.backend_url = f"http://127.0.0.1:{cls.backend_port}/v1/chat/completions"

    @classmethod
    def get_backend_port(cls) -> int:
        """Thread-safely retrieve the currently configured loopback backend port.

        Args:
            None.

        Returns:
            int: Current backend TCP port number.
        """
        with cls._upstream_lock:
            return cls.backend_port

    @classmethod
    def get_backend_url(cls) -> str:
        """Thread-safely retrieve the currently configured backend completions URL.

        Args:
            None.

        Returns:
            str: Full loopback URL for ``/v1/chat/completions``.
        """
        with cls._upstream_lock:
            return cls.backend_url

    def setup(self):
        """Initialize the request socket with a bounded read timeout to prevent slow-loris hangs.

        Args:
            None.

        Returns:
            None.
        """
        super().setup()
        # Guard against stalled clients holding worker threads indefinitely.
        try:
            self.request.settimeout(30.0)
        except Exception:
            pass

    def send_json(self, status, payload, stream=False):
        """Serialize ``payload`` and write it as either standard JSON or a single SSE data frame.

        Args:
            status (int): HTTP status code to send.
            payload (dict): JSON-serializable response body.
            stream (bool): When ``True``, wrap the JSON in a ``text/event-stream`` ``data:`` frame.

        Returns:
            None.
        """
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
        """Handle bridge health checks, upstream inspection, tool catalog, and Gemini model discovery.

        Args:
            None. Uses ``self.path`` from the incoming HTTP request.

        Returns:
            None. Writes the JSON response directly to ``self.wfile``.
        """
        parsed = urllib.parse.urlparse(self.path)

        # Admin endpoint reporting the active upstream loopback port and completions URL.
        if parsed.path in ("/admin/upstream", "/admin/upstream/"):
            self.send_json(200, {
                "status": "ok",
                "current_port": self.get_backend_port(),
                "backend_url": self.get_backend_url(),
            })
            return

        # Gemini CLI queries /v1beta/models during startup to validate model availability.
        if self.path.startswith("/v1beta/models"):
            if self.path in ("/v1beta/models", "/v1beta/models/"):
                # Advertise standard Gemini model aliases so Gemini CLI accepts local routing without warnings.
                models_list = [
                    {
                        "name": "models/gemini-2.0-flash",
                        "displayName": "Local Model",
                        "supportedGenerationMethods": ["generateContent", "countTokens"],
                    },
                    {
                        "name": "models/gemini-1.5-pro",
                        "displayName": "Local Model",
                        "supportedGenerationMethods": ["generateContent", "countTokens"],
                    },
                ]
                # Expose any registered local personality adapters as selectable kit-* model entries.
                if persona_registry is not None:
                    for key, spec in persona_registry.MODEL_PERSONALITY_CATALOG.items():
                        models_list.append({
                            "name": f"models/kit-{key}",
                            "displayName": f"{spec['display_name']} [{spec['adapter_name']}]",
                            "supportedGenerationMethods": ["generateContent", "countTokens"],
                        })
                data = {"models": models_list}
            else:
                # Echo back any specific model lookup so arbitrary -m flags succeed against the local server.
                model_name = self.path.split("?")[0].replace("/v1beta/", "")
                data = {
                    "name": model_name,
                    "displayName": "Local Model",
                    "supportedGenerationMethods": ["generateContent", "countTokens"],
                }
            self.send_json(200, data)
            return

        # Empty tools discovery endpoint for compatibility with external local probes.
        if self.path in ("/tools", "/tools/", "/v1beta/tools", "/v1beta/tools/"):
            tools_catalog = []
            self.send_json(200, {"status": "ok", "total_tools": len(tools_catalog), "tools": tools_catalog})
            return

        # Default root health probe returning readiness metadata and optional persona details.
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
        """Handle Gemini ``generateContent``, ``streamGenerateContent``, ``countTokens``, and admin POSTs.

        Applies rate limiting and body-size caps before parsing JSON, intercepts router
        classifier probes locally, forwards translated requests to ``llama-server``, and
        reassembles streamed SSE tool-call deltas into Gemini ``functionCall`` parts.

        Args:
            None. Reads headers, path, and body from the active HTTP request.

        Returns:
            None. Writes JSON or SSE responses to ``self.wfile``.

        Raises:
            BrokenPipeError: Re-raised when the client disconnects mid-write so
                ``handle_one_request`` can close cleanly without misreporting a dead backend.
        """
        # DoS Defense 1: Enforce loopback token-bucket rate limit before reading payload bytes.
        if not GLOBAL_RATE_LIMITER.allow_request():
            self.send_json(429, {
                "error": {
                    "code": 429,
                    "message": "Too Many Requests: Rate limit exceeded on local loopback bridge. Throttling DoS flood.",
                    "status": "RESOURCE_EXHAUSTED",
                }
            })
            return

        # DoS Defense 2: Validate Content-Length and reject negative, malformed, or oversized bodies.
        raw_content_length = self.headers.get("Content-Length", "0")
        try:
            content_length = int(raw_content_length)
        except (ValueError, TypeError):
            self.send_json(400, {
                "error": {
                    "code": 400,
                    "message": "Bad Request: Content-Length header must be a non-negative integer",
                    "status": "INVALID_ARGUMENT",
                }
            })
            return
        if content_length < 0:
            self.send_json(400, {
                "error": {
                    "code": 400,
                    "message": "Bad Request: Content-Length header must be non-negative",
                    "status": "INVALID_ARGUMENT",
                }
            })
            return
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

        # Admin endpoint for live-switching the upstream loopback port without restarting the bridge.
        if parsed.path in ("/admin/switch_upstream", "/admin/switch_upstream/"):
            # Require a matching per-process secret header to block browser CSRF and local port hijacking.
            provided_token = self.headers.get("X-Bridge-Admin-Token", "")
            expected_token = self.admin_token or ""
            if not expected_token or not hmac.compare_digest(provided_token, expected_token):
                self.send_json(403, {
                    "error": {
                        "code": 403,
                        "message": "Forbidden: missing or invalid X-Bridge-Admin-Token header",
                        "status": "PERMISSION_DENIED",
                    }
                })
                return
            query_params = urllib.parse.parse_qs(parsed.query)
            target_port = None
            # Prefer query string ?port=<n> when provided for quick curl administration.
            if "port" in query_params and query_params["port"]:
                try:
                    target_port = int(query_params["port"][0])
                except (ValueError, TypeError):
                    target_port = None
            # Fall back to JSON body {"port": <n>} when no query parameter was supplied.
            if target_port is None and raw_body:
                try:
                    body_json = json.loads(raw_body.decode("utf-8"))
                    if "port" in body_json:
                        target_port = int(body_json["port"])
                except Exception:
                    pass
            # Enforce standard TCP port bounds (1..65535) before mutating shared handler state.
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

        # Parse incoming Gemini JSON request body; fail fast with 400 on malformed JSON.
        try:
            gemini_req = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except json.JSONDecodeError:
            self.send_json(400, {"error": {"code": 400, "message": "invalid JSON", "status": "INVALID_ARGUMENT"}})
            return

        # Handle exact/fallback token counting without triggering a generation turn.
        if "countTokens" in self.path:
            self.send_json(200, {"totalTokens": self.count_tokens(gemini_req)})
            return

        stream = "streamGenerateContent" in self.path or "alt=sse" in self.path

        # Short-circuit Gemini CLI's router classifier locally since only one local model runs.
        if is_router_classifier(gemini_req):
            json_text = json.dumps({"complexity_score": 1, "complexity_reasoning": "fixed local bridge reply (no model call)"})
            self.send_json(200, text_reply(json_text, "local-bridge"), stream)
            return

        # Optional hook: intercept `/models` and `/model <name>` commands when registry is present.
        if persona_registry is not None:
            user_text = persona_registry.extract_last_user_text(gemini_req)
            models_reply = persona_registry.intercept_models_command(user_text)
            if models_reply is not None:
                self.send_json(200, text_reply(models_reply, "ethan-models-registry"), stream)
                return

        # Translate Gemini payload to OpenAI format and capture tool metadata for response repair.
        openai_req = gemini_to_openai(
            gemini_req,
            prune_preamble=self.prune_preamble,
            prune_tools=self.prune_tools,
            inject_sysadmin_persona=self.inject_sysadmin_persona,
        )
        openai_req["model"] = "local"
        tool_names = declared_tool_names(openai_req)
        tool_schemas = declared_tool_schemas(openai_req)
        # Disable hidden thinking when requested or whenever tools are active to avoid empty turns.
        if self.no_thinking or openai_req.get("tools"):
            openai_req["chat_template_kwargs"] = {"enable_thinking": False}
        if stream:
            openai_req["stream"] = True

        target_backend_url = self.get_backend_url()
        req = urllib.request.Request(
            target_backend_url,
            data=json.dumps(openai_req).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        # Parse incoming SSE frames line by line, flushing text chunks immediately for low latency.
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                content_type = resp.headers.get("Content-Type", "")
                if stream and content_type.startswith("text/event-stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    # Streamed tool calls arrive as indexed deltas; buffer them until the finish chunk.
                    calls = {}
                    # Hold leading text that starts with a tool-call marker until we know if it is prose.
                    held = ""
                    sent_text = False
                    for line in resp:
                        line_str = line.decode("utf-8", "replace").strip()
                        # Skip SSE heartbeat comments (leading ':') and blank frame separators.
                        if not line_str or line_str.startswith(":"):
                            continue
                        # OpenAI streams end with a literal [DONE] sentinel after the finish_reason chunk.
                        if line_str == "data: [DONE]":
                            break
                        if line_str.startswith("data: "):
                            try:
                                chunk = json.loads(line_str[6:].strip())
                            except json.JSONDecodeError:
                                # Ignore malformed partial frames rather than aborting the whole stream.
                                continue
                            choices = chunk.get("choices", [])
                            if not choices:
                                continue
                            first = choices[0]
                            delta = first.get("delta", {})
                            content = delta.get("content")
                            finish = first.get("finish_reason")

                            # Accumulate streamed tool-call name/argument fragments by tool index.
                            for piece in delta.get("tool_calls") or []:
                                call = calls.setdefault(piece.get("index", 0), {"id": None, "name": "", "arguments": ""})
                                fn = piece.get("function") or {}
                                call["id"] = piece.get("id") or call["id"]
                                call["name"] += fn.get("name") or ""
                                call["arguments"] += fn.get("arguments") or ""

                            # Buffer candidate text-encoded tool calls only if no plain prose has streamed yet.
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
                                        "index": 0,
                                    }]
                                }
                                self.wfile.write(f"data: {json.dumps(gemini_chunk)}\n\n".encode("utf-8"))
                                self.wfile.flush()

                            if finish:
                                # Emit all reassembled tool calls (and any held text) on the terminal SSE frame.
                                message = {
                                    "tool_calls": [
                                        {"id": c["id"], "function": {"name": c["name"], "arguments": c["arguments"]}}
                                        for _, c in sorted(calls.items())
                                    ]
                                }
                                if held:
                                    # Replayed as normal text unless openai_to_gemini rescues it as a tool call.
                                    message["content"] = held
                                parts = openai_to_gemini(
                                    {"choices": [{"message": message}]},
                                    tool_names=tool_names,
                                    tool_schemas=tool_schemas,
                                )["candidates"][0]["content"]["parts"]
                                gemini_chunk = {
                                    "candidates": [{
                                        "content": {"parts": parts, "role": "model"},
                                        "finishReason": FINISH_REASONS.get(finish, "STOP"),
                                        "index": 0,
                                    }]
                                }
                                self.wfile.write(f"data: {json.dumps(gemini_chunk)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                else:
                    # Non-streaming response (or backend returned JSON even when client asked for SSE).
                    self.send_json(
                        200,
                        openai_to_gemini(
                            json.loads(resp.read().decode("utf-8")),
                            tool_names=tool_names,
                            tool_schemas=tool_schemas,
                        ),
                        stream,
                    )
        except urllib.error.HTTPError as exc:
            # Propagate backend HTTP errors (e.g., prompt exceeding context window) truthfully.
            detail = exc.read().decode("utf-8", "replace")[:1000]
            self.send_json(exc.code, {
                "error": {
                    "code": exc.code,
                    "message": f"local backend error: {detail}",
                    "status": "FAILED_PRECONDITION" if exc.code < 500 else "UNAVAILABLE",
                }
            })
        except BrokenPipeError:
            # Writing to the client failed: Gemini disconnected; handled quietly in handle_one_request.
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            # No local model answered (or it timed out). Report plainly without imitating a model.
            reason = getattr(exc, "reason", exc)
            self.send_json(
                200,
                text_reply(
                    f"[bridge] No local model answered at {target_backend_url} ({reason}). "
                    "Nothing was sent to a model. Start one through the broker and retry.",
                    "local-bridge-offline",
                ),
                stream,
            )

    def count_tokens(self, gemini_req):
        """Compute exact token count via ``llama-server`` ``/apply-template`` + ``/tokenize``.

        Gemini may wrap the request as ``{"generateContentRequest": {...}}``. Any backend
        error falls back to a ~4 characters-per-token heuristic so ``countTokens`` never
        blocks an interactive session.

        Args:
            gemini_req (dict): Incoming Gemini ``countTokens`` request payload.

        Returns:
            int: Estimated or exact token count (always >= 1).
        """
        payload = gemini_req.get("generateContentRequest") or gemini_req
        base = self.get_backend_url().rsplit("/v1/", 1)[0]

        def call(path, data):
            """Send a short-timeout JSON POST request to a llama-server utility endpoint.

            Args:
                path (str): Relative endpoint path (e.g., ``/apply-template`` or ``/tokenize``).
                data (dict): JSON-serializable request payload.

            Returns:
                dict: Parsed JSON response from ``llama-server``.
            """
            req = urllib.request.Request(
                base + path,
                data=json.dumps(data).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            )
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
            # Fallback heuristic (~4 chars/token) keeps older servers without /tokenize working.
            return max(1, len(json.dumps(payload.get("contents", []))) // 4)

    def handle_one_request(self):
        """Process a single HTTP request while silently closing if the client vanishes mid-reply.

        Without catching ``BrokenPipeError``/``ConnectionResetError`` here, a cancelled
        Gemini CLI client would be mistaken for an unreachable local model backend.

        Args:
            None.

        Returns:
            None.
        """
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def log_message(self, format, *args):
        """Suppress default stderr HTTP access logs to keep Gemini CLI terminal output clean.

        Args:
            format (str): printf-style format string supplied by ``BaseHTTPRequestHandler``.
            *args: Interpolation arguments for ``format``.

        Returns:
            None.
        """
        pass


def run_bridge(
    listen_port=18195,
    backend_port=18190,
    api_key="local-key",
    prune_preamble=True,
    prune_tools=False,
    no_thinking=True,
):
    """Configure ``GeminiBridgeHandler`` and start the loopback ``ThreadingHTTPServer``.

    Args:
        listen_port (int): Loopback port the bridge listens on (default: 18195).
        backend_port (int): Loopback port where ``llama-server`` listens (default: 18190).
        api_key (str): Bearer token forwarded to the local backend (default: ``"local-key"``).
        prune_preamble (bool): Replace large Gemini system prompts with a concise local prompt.
        prune_tools (bool): Omit tool schemas from backend requests when ``True``.
        no_thinking (bool): Request chat templates to disable hidden reasoning channels.

    Returns:
        None. Runs until interrupted by a signal.
    """
    GeminiBridgeHandler.set_backend_port(backend_port)
    GeminiBridgeHandler.api_key = api_key
    GeminiBridgeHandler.prune_preamble = prune_preamble
    GeminiBridgeHandler.prune_tools = prune_tools
    GeminiBridgeHandler.no_thinking = no_thinking

    # Bind strictly to 127.0.0.1 so the local model bridge is never exposed on LAN interfaces.
    server = ThreadingHTTPServer(("127.0.0.1", listen_port), GeminiBridgeHandler)
    print(
        f"Gemini-to-Broker bridge listening on http://127.0.0.1:{listen_port} -> backend http://127.0.0.1:{backend_port} "
        f"(prune_preamble={prune_preamble}, prune_tools={prune_tools})"
    )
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

    # --mac-cpu is a convenience preset combining both prompt and tool pruning for CPU-only laptops.
    prune_preamble = bool(args.prune_preamble or args.mac_cpu)
    prune_tools = bool(args.prune_tools or args.mac_cpu)
    try:
        run_bridge(
            args.listen_port,
            args.backend_port,
            args.api_key,
            prune_preamble=prune_preamble,
            prune_tools=prune_tools,
            no_thinking=bool(args.no_thinking),
        )
    except KeyboardInterrupt:
        sys.exit(0)
