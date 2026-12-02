"""A tiny local fake model server, so the examples make real HTTP model calls without an API key or cost.

Speaks just enough of three APIs for an agent loop with one tool:
  * OpenAI Chat Completions  POST .../chat/completions   (also Azure OpenAI's /openai/deployments/<d>/... paths;
                                                          non-streaming and streaming with usage)
  * OpenAI Responses         POST .../responses          (what the OpenAI Agents SDK uses by default)
  * Anthropic Messages       POST .../messages

Scripted and stateless: if the request already contains a tool result, the model answers; otherwise, if the request
offers tools, it calls the first one with {"city": "Paris"}; otherwise it answers. Token usage is fixed so tests can
check the numbers: a tool-call turn costs TOOL_TURN tokens, an answer turn ANSWER_TURN.
"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOOL_TURN = (100, 20)    # (input tokens, output tokens) of the turn that asks for the tool
ANSWER_TURN = (150, 30)  # of the turn that answers after the tool result
ANSWER = "It is sunny and 21 C in Paris."
ARGS = {"city": "Paris"}
CUT_OFF = "[cut-off]"  # a prompt containing this gets an answer that stops at the output limit (finish "length")
DEFAULT_MODEL = "gpt-4o-mini"


def _has_tool_result_openai(messages) -> bool:
    return any(isinstance(m, dict) and m.get("role") == "tool" for m in messages or [])


def _has_tool_result_responses(items) -> bool:
    if not isinstance(items, list):
        return False
    return any(isinstance(i, dict) and i.get("type") == "function_call_output" for i in items)


def _has_tool_result_anthropic(messages) -> bool:
    for m in messages or []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            return True
    return False


def _tool_name_openai(tools) -> str | None:
    for t in tools or []:
        if isinstance(t, dict):
            fn = t.get("function") or {}
            name = fn.get("name") or t.get("name")
            if name:
                return name
    return None


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fake-llm/1"

    def log_message(self, *args):  # quiet
        pass

    def _body(self) -> dict:
        n = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            return json.loads(raw or b"{}")
        except ValueError:
            return {}

    def _send(self, status: int, doc: dict):
        data = json.dumps(doc).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802 - some clients probe /models
        self._send(200, {"object": "list", "data": [{"id": DEFAULT_MODEL, "object": "model", "owned_by": "fake"}]})

    def do_POST(self):  # noqa: N802
        path = self.path.split("?")[0].rstrip("/")
        body = self._body()
        self.server.calls.append(path)
        if path.endswith("/chat/completions"):
            return self._chat(body)
        if path.endswith("/responses"):
            return self._responses(body)
        if path.endswith("/messages"):
            return self._anthropic(body)
        if path.endswith("/embeddings"):
            return self._send(200, {"object": "list", "model": body.get("model") or "text-embedding-3-small",
                                    "data": [{"object": "embedding", "index": 0, "embedding": [0.0] * 8}],
                                    "usage": {"prompt_tokens": 5, "total_tokens": 5}})
        self._send(404, {"error": {"message": f"fake-llm: no route {path}", "type": "invalid_request_error"}})

    # ------------------------------------------------------------ OpenAI Chat Completions
    def _chat(self, body: dict):
        model = body.get("model") or DEFAULT_MODEL
        tool = _tool_name_openai(body.get("tools"))
        cut = CUT_OFF in json.dumps(body.get("messages"))
        answer = _has_tool_result_openai(body.get("messages")) or not tool or cut
        pin, pout = ANSWER_TURN if answer else TOOL_TURN
        usage = {"prompt_tokens": pin, "completion_tokens": pout, "total_tokens": pin + pout}
        cid, created = f"chatcmpl-fake{int(time.time() * 1000)}", int(time.time())
        call = {"id": "call_fake_1", "type": "function", "function": {"name": tool, "arguments": json.dumps(ARGS)}}
        if not body.get("stream"):
            msg = {"role": "assistant", "content": ANSWER} if answer else \
                {"role": "assistant", "content": None, "tool_calls": [call]}
            return self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": model,
                                    "system_fingerprint": "fp_fake",
                                    "choices": [{"index": 0, "message": msg, "finish_reason":
                                                 "length" if cut else "stop" if answer else "tool_calls"}],
                                    "usage": usage})
        chunks = [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]
        if answer:
            chunks.append({"index": 0, "delta": {"content": ANSWER}, "finish_reason": None})
        else:
            chunks.append({"index": 0, "delta": {"tool_calls": [{"index": 0, **call}]}, "finish_reason": None})
        chunks.append({"index": 0, "delta": {}, "finish_reason": "length" if cut else "stop" if answer else "tool_calls"})
        events = [{"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [c]} for c in chunks]
        if (body.get("stream_options") or {}).get("include_usage"):
            events.append({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                           "choices": [], "usage": usage})
        self._sse([json.dumps(e) for e in events] + ["[DONE]"])

    def _sse(self, payloads: list[str], named: list[str] | None = None):
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.end_headers()
        for i, p in enumerate(payloads):
            event = f"event: {named[i]}\n" if named else ""
            self.wfile.write(f"{event}data: {p}\n\n".encode())
            self.wfile.flush()
        self.close_connection = True

    # ------------------------------------------------------------ OpenAI Responses
    def _responses(self, body: dict):
        model = body.get("model") or DEFAULT_MODEL
        tool = _tool_name_openai(body.get("tools"))
        answer = _has_tool_result_responses(body.get("input")) or not tool
        pin, pout = ANSWER_TURN if answer else TOOL_TURN
        now = int(time.time())
        if answer:
            output = [{"type": "message", "id": "msg_fake_1", "status": "completed", "role": "assistant",
                       "content": [{"type": "output_text", "text": ANSWER, "annotations": []}]}]
        else:
            output = [{"type": "function_call", "id": "fc_fake_1", "call_id": "call_fake_1", "name": tool,
                       "arguments": json.dumps(ARGS), "status": "completed"}]
        resp = {"id": f"resp_fake{now}", "object": "response", "created_at": now, "status": "completed",
                "model": model, "output": output, "parallel_tool_calls": True, "tool_choice": "auto",
                "tools": body.get("tools") or [], "temperature": 1.0, "top_p": 1.0, "error": None,
                "incomplete_details": None, "instructions": body.get("instructions"), "metadata": {},
                "text": {"format": {"type": "text"}}, "truncation": "disabled",
                "usage": {"input_tokens": pin, "output_tokens": pout, "total_tokens": pin + pout,
                          "input_tokens_details": {"cached_tokens": 0},
                          "output_tokens_details": {"reasoning_tokens": 0}}}
        if not body.get("stream"):
            return self._send(200, resp)
        created = {**resp, "status": "in_progress", "output": [], "usage": None}
        events = [("response.created", {"type": "response.created", "response": created, "sequence_number": 0})]
        for i, item in enumerate(output):
            events.append(("response.output_item.added", {"type": "response.output_item.added", "output_index": i,
                                                          "item": item, "sequence_number": len(events)}))
            events.append(("response.output_item.done", {"type": "response.output_item.done", "output_index": i,
                                                         "item": item, "sequence_number": len(events)}))
        events.append(("response.completed", {"type": "response.completed", "response": resp,
                                              "sequence_number": len(events)}))
        self._sse([json.dumps(e) for _, e in events], [n for n, _ in events])

    # ------------------------------------------------------------ Anthropic Messages
    def _anthropic(self, body: dict):
        model = body.get("model") or "claude-haiku-4-5"
        tools = body.get("tools") or []
        tool = next((t.get("name") for t in tools if isinstance(t, dict) and t.get("name")), None)
        answer = _has_tool_result_anthropic(body.get("messages")) or not tool
        pin, pout = ANSWER_TURN if answer else TOOL_TURN
        content = [{"type": "text", "text": ANSWER}] if answer else \
            [{"type": "tool_use", "id": "toolu_fake_1", "name": tool, "input": ARGS}]
        msg = {"id": f"msg_fake{int(time.time() * 1000)}", "type": "message", "role": "assistant", "model": model,
               "content": content, "stop_reason": "end_turn" if answer else "tool_use", "stop_sequence": None,
               "usage": {"input_tokens": pin, "output_tokens": pout, "cache_creation_input_tokens": 0,
                         "cache_read_input_tokens": 0}}
        if not body.get("stream"):
            return self._send(200, msg)
        start = {**msg, "content": [], "stop_reason": None, "usage": {"input_tokens": pin, "output_tokens": 1}}
        events = [("message_start", {"type": "message_start", "message": start})]
        for i, block in enumerate(content):
            if block["type"] == "text":
                events += [("content_block_start", {"type": "content_block_start", "index": i,
                                                    "content_block": {"type": "text", "text": ""}}),
                           ("content_block_delta", {"type": "content_block_delta", "index": i,
                                                    "delta": {"type": "text_delta", "text": block["text"]}})]
            else:
                events += [("content_block_start", {"type": "content_block_start", "index": i,
                                                    "content_block": {**block, "input": {}}}),
                           ("content_block_delta", {"type": "content_block_delta", "index": i,
                                                    "delta": {"type": "input_json_delta",
                                                              "partial_json": json.dumps(ARGS)}})]
            events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
        events += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": msg["stop_reason"],
                                                                         "stop_sequence": None},
                                      "usage": {"output_tokens": pout}}),
                   ("message_stop", {"type": "message_stop"})]
        self._sse([json.dumps(e) for _, e in events], [n for n, _ in events])


class QuietServer(ThreadingHTTPServer):
    """Clients that drop a kept-alive connection when they exit are normal here, not errors worth a traceback."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            super().handle_error(request, client_address)


class FakeLLM:
    """Context manager: `with FakeLLM() as llm: OpenAI(base_url=llm.openai_url, api_key="fake")`."""

    def __init__(self):
        self.server = QuietServer(("127.0.0.1", 0), _Handler)
        self.server.calls = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    @property
    def openai_url(self) -> str:
        return self.base + "/v1"

    @property
    def calls(self) -> list[str]:
        return list(self.server.calls)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


if __name__ == "__main__":  # manual check: python fake_model.py, then point a client at the printed URL
    with FakeLLM() as llm:
        print("fake model server on", llm.openai_url, "(Ctrl+C to stop)")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
