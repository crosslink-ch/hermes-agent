from __future__ import annotations

from hermes_cli.runtime_provider_custom import custom_provider_config_path_for_url, named_custom_provider_config_path


def _coerce_timeout(raw: object) -> float | None:
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return None
    return timeout if timeout > 0 else None


def _stale_provider_keys(provider_id: str, base_url: str | None, config: dict) -> tuple[str, ...]:
    """Fresh custom sessions identify their endpoint by URL; restored pins carry its name."""
    if provider_id == "custom":
        path = custom_provider_config_path_for_url(base_url, config)
        fallback = ("custom",)
    elif provider_id.startswith("custom:"):
        path = named_custom_provider_config_path(provider_id, config)
        # Keep literal pin metadata working before falling back to adapter-wide settings.
        fallback = (provider_id, "custom")
    else:
        return (provider_id,)
    return (path[1], *fallback) if path and path[0] == "providers" else fallback


def _configured_timeout(provider_id: str, model: str | None, model_key: str, provider_key: str,
                        *, base_url: str | None = None) -> float | None:
    """Within each provider, the exact model override wins over the provider default."""
    if not provider_id:
        return None
    try:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    except Exception:
        return None
    providers = config.get("providers") if isinstance(config, dict) else None
    if not isinstance(providers, dict):
        return None
    keys = _stale_provider_keys(provider_id, base_url, config) if provider_key == "stale_timeout_seconds" else (provider_id,)
    for key in keys:
        provider_config = providers.get(key)
        if not isinstance(provider_config, dict):
            continue
        model_config = _get_model_config(provider_config, model)
        timeout = _coerce_timeout(model_config.get(model_key)) if model_config else None
        if timeout is None:
            timeout = _coerce_timeout(provider_config.get(provider_key))
        if timeout is not None:
            return timeout
    return None


def get_provider_request_timeout(provider_id: str, model: str | None = None) -> float | None:
    """Return a configured provider request timeout in seconds, if any."""
    return _configured_timeout(provider_id, model, "timeout_seconds", "request_timeout_seconds")


def get_provider_stale_timeout(provider_id: str, model: str | None = None, *, base_url: str | None = None) -> float | None:
    """Return the route's configured stale timeout for streaming and buffered calls, if any."""
    return _configured_timeout(provider_id, model, "stale_timeout_seconds", "stale_timeout_seconds", base_url=base_url)


def _get_model_config(provider_config: dict[str, object], model: str | None) -> dict[str, object] | None:
    if not model:
        return None
    models = provider_config.get("models", {})
    model_config = models.get(model, {}) if isinstance(models, dict) else {}
    return model_config if isinstance(model_config, dict) else None
