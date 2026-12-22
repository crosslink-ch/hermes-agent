"""Shared Anthropic prior-turn thinking retention policy.

Anthropic preserves and bills prior assistant thinking on Opus 4.5+, Sonnet
4.6+ and Haiku 5.5+ (plus the newer Fable/Mythos families). Older models
accept replayed blocks but strip them server-side. Keep the model capability
and the per-endpoint replay contract in one place so message conversion and
context accounting cannot diverge.

Unknown or future Claude ids default to keep: replaying a block the API
strips costs nothing, while stripping on a model that keeps it rewrites the
cached prefix on every call. Only the known last-turn-only generations
(Claude 3, Haiku < 5.5, Opus < 4.5, Sonnet < 4.6) strip. Non-Claude ids never keep.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from agent.anthropic_endpoints import (
    _is_claude_platform_endpoint,
    _is_deepseek_anthropic_endpoint,
    _is_kimi_family_endpoint,
    _is_minimax_anthropic_endpoint,
    _is_nous_portal_endpoint,
    _is_third_party_anthropic_endpoint,
    _model_name_is_deepseek_thinking,
)


logger = logging.getLogger(__name__)

_CLAUDE_VERSION_RE = re.compile(
    # Semantic minors are short version components. Snapshot dates such as
    # claude-opus-4-20250514 must remain 4.0 rather than becoming 4.20250514.
    r"claude[-_.](opus|sonnet|haiku|fable|mythos)[-_.](\d+)(?:[-_.](\d{1,2})(?=$|[-_.]))?",
    re.IGNORECASE,
)
# Claude 3.x ids put the family after the version (claude-3-5-haiku); 4+ ids are version-gated below.
_LAST_TURN_ONLY_RE = re.compile(r"claude[-_.]?3(?!\d)", re.IGNORECASE)
_KEEP_ALL_FROM = {"opus": (4, 5), "sonnet": (4, 6), "haiku": (5, 5)}


def claude_family_version(model: Any) -> tuple[str, tuple[int, int]] | None:
    if not isinstance(model, str):
        return None
    match = _CLAUDE_VERSION_RE.search(model.strip())
    if not match:
        return None
    family = match.group(1).lower()
    major = int(match.group(2))
    minor = int(match.group(3) or 0)
    return family, (major, minor)


def model_preserves_prior_thinking(model: Any) -> bool:
    """Whether Anthropic keeps prior assistant thinking in model-visible context."""
    if not isinstance(model, str) or "claude" not in model.lower() or _LAST_TURN_ONLY_RE.search(model):
        return False
    parsed = claude_family_version(model)
    if parsed is None:
        return True
    family, version = parsed
    return version >= _KEEP_ALL_FROM.get(family, (5, 0))


# Routes whose thinking blocks carry signatures the upstream verifies: they replay signed blocks, and a
# signature 400 there is healed by anthropic_thinking_replay's durable suppression.
SIGNED_REPLAY_ROUTES = frozenset({"native", "minimax"})


def _is_off_anthropic(base_url: Any) -> bool:
    return _is_third_party_anthropic_endpoint(base_url) and not _is_nous_portal_endpoint(base_url)


# First match wins; an unmatched relay host is ``third_party``. DeepSeek models never sign, so they
# keep the unsigned-only contract on any host but Anthropic's own, Claude platforms included.
# The MiniMax endpoint rule comes FIRST: MiniMax serves third-party models (DeepSeek-Flash) under
# its OWN contract — it returns SIGNED thinking blocks and accepts them back unchanged — so the
# DeepSeek model-name heuristic must not strip them there (it would silently drop the model's
# prior-turn reasoning on every multi-turn tool loop).
_ROUTE_RULES = (
    ("kimi", lambda url, model: _is_kimi_family_endpoint(url, model)),
    ("minimax", lambda url, model: _is_minimax_anthropic_endpoint(url)),
    ("deepseek", lambda url, model: _is_deepseek_anthropic_endpoint(url)
        or (_is_off_anthropic(url) and _model_name_is_deepseek_thinking(model))),
    ("native", lambda url, model: not _is_off_anthropic(url) or _is_claude_platform_endpoint(url)),
)


# Exception types whose ``thinking_replay`` lookup failure was already logged. The route is resolved
# several times per request, so each kind of failure is reported once per process.
_LOGGED_REPLAY_LOOKUP_FAILURES: set[str] = set()


def _custom_provider_declares_native(base_url: Any) -> bool:
    """Whether the custom provider entry serving ``base_url`` sets ``thinking_replay: native`` (a relay
    that forwards Anthropic-signed blocks to an upstream able to verify them). The config is read
    without mutation; any config or lookup error fails closed to the strip-all default and is logged
    by exception type, so an opted-in relay never loses replay without a trace."""
    if not isinstance(base_url, str) or not base_url.strip():
        return False
    try:
        from hermes_cli.config import get_custom_provider_thinking_replay, load_config_readonly

        return get_custom_provider_thinking_replay(base_url, config=load_config_readonly()) == "native"
    except Exception as exc:  # health: allow BLE001 -- fail closed on any error; its text may hold a credential, so only the type is logged
        # The base_url may embed credentials and a config error can quote it or a config value:
        # log the exception type only, never its message or traceback.
        kind = type(exc).__name__
        if kind not in _LOGGED_REPLAY_LOOKUP_FAILURES:
            _LOGGED_REPLAY_LOOKUP_FAILURES.add(kind)
            logger.warning(
                "thinking_replay lookup failed (%s); custom Anthropic relays keep the default and "
                "prior thinking is stripped there until the config loads again", kind)
        return False


def anthropic_thinking_route(base_url: Any, model: Any) -> str:
    """Which thinking-replay contract an Anthropic Messages request follows: ``kimi`` (replay as-is),
    ``deepseek`` (unsigned only), ``native`` (Anthropic-signed blocks: the direct API, Nous Portal,
    Bedrock, Vertex AI, Azure AI Foundry), ``minimax`` (its own signed blocks, returned unchanged on
    every turn as its docs require) or ``third_party`` (an unknown relay that cannot verify Anthropic
    signatures: strip all). A custom provider entry can opt its relay into ``native`` with
    ``thinking_replay: native``; the built-in rules above still win. The converter, accounting and
    signature-rejection state share this."""
    route = next((route for route, matches in _ROUTE_RULES if matches(base_url, model)), None)
    if route is not None:
        return route
    return "native" if _custom_provider_declares_native(base_url) else "third_party"


def route_replays_prior_thinking(route: str, model: Any) -> bool:
    """Whether ``route`` replays signed thinking on assistant turns before the in-flight tool loop."""
    return route == "minimax" or (route == "native" and model_preserves_prior_thinking(model))


def native_anthropic_preserves_prior_thinking(base_url: Any, model: Any) -> bool:
    """True when the route replays (and the model keeps) signed thinking from earlier turns, so stale
    thinking reaches the wire and accounting must charge the signed carriers."""
    return route_replays_prior_thinking(anthropic_thinking_route(base_url, model), model)
