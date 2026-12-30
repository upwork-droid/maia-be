"""The chat model (OpenAI), behind one interface. Used by the router (strict JSON schema) and the answer (streamed text)."""
import asyncio
import json
import logging

from openai import AsyncOpenAI

from . import config, roles

log = logging.getLogger("chatbot")
USAGE = {}   # model -> {"calls", "input", "cached", "output"}: tokens used in this process (the eval reads it per question)


def _count(model, usage):
    if usage is None:
        return
    u = USAGE.setdefault(model, {"calls": 0, "input": 0, "cached": 0, "output": 0})
    det = getattr(usage, "prompt_tokens_details", None)
    u["calls"] += 1
    u["input"] += getattr(usage, "prompt_tokens", 0) or 0
    u["cached"] += (getattr(det, "cached_tokens", 0) or 0) if det else 0
    u["output"] += getattr(usage, "completion_tokens", 0) or 0


def usage_snapshot():
    return {m: dict(v) for m, v in USAGE.items()}


_CLIENTS = {}   # one client per event loop: a client's open connections belong to the loop that made them

# OpenAI messages that mean "stop, fix the key or budget": not worth a retry
FATAL = ("insufficient_quota", "invalid_api_key", "incorrect api key", "authentication", "permission denied")


def client():
    loop = asyncio.get_running_loop()
    if loop not in _CLIENTS:
        for old in [lp for lp in _CLIENTS if lp.is_closed()]:
            del _CLIENTS[old]
        _CLIENTS[loop] = AsyncOpenAI(timeout=config.OPENAI_TIMEOUT, max_retries=2)
    return _CLIENTS[loop]


def reply_text(resp):
    """The reply's text: content (a string or a list of parts), else reasoning_content."""
    msg = resp.choices[0].message
    content = msg.content
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else (getattr(p, "text", "") or str(p)) for p in content)
    return content or getattr(msg, "reasoning_content", None) or ""


def _json_from(text):
    if "{" not in text:
        raise ValueError(f"no JSON in the model reply: {text[:200]!r}")
    return json.loads(text[text.find("{"): text.rfind("}") + 1], strict=False)


async def complete_json(messages, schema, name="route", model=None, effort=None):
    """One call that must return a JSON object matching `schema` (the router model unless `model` is given)."""
    model = model or config.ROUTER_MODEL
    effort = config.ROUTER_REASONING_EFFORT if effort is None else effort
    kw = {"reasoning_effort": effort} if effort else {}
    # a kind of call with its own time limit (config.CALL_TIMEOUT_S): cut there, and no hidden retries inside the client (its 2
    # would triple the wait); the caller owns the retry (router.route retries a reading once)
    limit = config.CALL_TIMEOUT_S.get(name)
    c = client().with_options(timeout=limit, max_retries=0) if limit else client()
    r = await c.chat.completions.create(
        model=model, messages=roles.with_note(messages),
        response_format={"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}, **kw)
    _count(model, getattr(r, "usage", None))
    return _json_from(reply_text(r))


async def stream_text(messages, info=None):
    """Yields the answer in pieces as it is written. info: filled with finish_reason ("length" = stopped at the token limit, so the
    text is cut off)."""
    info = {} if info is None else info
    kw = {"max_completion_tokens": config.ANSWER_MAX_TOKENS}
    if config.REASONING_EFFORT:
        kw["reasoning_effort"] = config.REASONING_EFFORT
    s = await client().chat.completions.create(model=config.CHAT_MODEL, messages=roles.with_note(messages), stream=True,
                                               stream_options={"include_usage": True}, **kw)
    async for chunk in s:
        if getattr(chunk, "usage", None):   # the last chunk carries the token counts
            _count(config.CHAT_MODEL, chunk.usage)
        if chunk.choices and chunk.choices[0].finish_reason:
            info["finish_reason"] = chunk.choices[0].finish_reason
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
