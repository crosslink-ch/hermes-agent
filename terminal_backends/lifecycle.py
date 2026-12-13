"""Sandbox lifecycle for the terminal tool: idle reaping, teardown, manual/atexit
cleanup, and the lazy ensure_task_env bring-up. The env cache dicts and locks
stay in tools.terminal_tool (tests patch them there) and are read through it
at call time.

Split out of ``tools/terminal_tool.py``; every public/patched name is re-imported there,
so ``tools.terminal_tool.<name>`` keeps resolving (and monkeypatching) as before.
"""
from __future__ import annotations


import logging
import sys
import inspect
import threading
import time
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Optional, Hashable

from terminal_backends.backends import (
    _container_config_from_config,
    _local_config_from_config,
    _ssh_config_from_config,
)
from terminal_backends.environment_foreground import kill_live_foreground_processes
from terminal_backends.teardown_scope import owner_scope, wait_for_finalizers
from terminal_backends.config import _quiet, _CONTAINER_BACKENDS, _apply_task_cwd_override, _is_unusable_container_cwd

def _environment_is_persistent(env: Any) -> bool:
    return bool(getattr(env, "_session_scoped", False) or getattr(env, "_persistent", False)
                or getattr(env, "persistent_filesystem", False))

# Log-record parity with the origin module.
logger = logging.getLogger("tools.terminal_tool")


def _create_configured_env(
    config: dict[str, Any], env_type: str, *, image: str, cwd: str, timeout: int,
    task_id: str, host_cwd: Optional[str], local_config: Optional[dict] = None,
    container_config: Optional[dict] = None, ssh_config: Optional[dict] = None,
    session_scoped: bool = False, resolution=None,
):
    """``_create_environment`` with the ssh/container kwargs shaped from *config*
    (shared by the terminal tool and the lazy :func:`ensure_task_env` bring-up)."""
    constructor = (_tt._create_environment if resolution is not None and resolution.named
                   else backends._create_environment)
    from terminal_backends.config import _is_container_backend
    return constructor(
        env_type=env_type, image=image, cwd=cwd, timeout=timeout,
        ssh_config=ssh_config if ssh_config is not None else (_ssh_config_from_config(config) if env_type == "ssh" else None),
        container_config=(
            container_config if container_config is not None else
            (_container_config_from_config(config) if _is_container_backend(env_type) else None)
        ),
        local_config=(local_config if local_config is not None else _local_config_from_config(config)) if env_type == "local" else None, task_id=task_id, host_cwd=host_cwd,
        session_scoped=session_scoped,
    )


def _cleanup_env(env: Any, *, force_remove: Optional[bool] = None) -> None:
    """Tear down one environment via cleanup()/stop()/terminate(), whichever it has.

    ``force_remove`` is forwarded to ``cleanup()`` only when given and the backend's
    signature accepts it (``DockerEnvironment``, issue #20561; other backends don't).
    Shared by ``cleanup_vm``, the idle reaper and the prompt-time backend probe so
    the signature check lives in one place. Runs in the env's owning profile scope:
    the reaper thread and atexit carry none, so sync-back and snapshot stores would
    otherwise write into the launch profile's home.
    """
    with owner_scope(env):
        if hasattr(env, 'cleanup'):
            if force_remove is not None and "force_remove" in inspect.signature(env.cleanup).parameters:
                env.cleanup(force_remove=force_remove)
            else:
                env.cleanup()
        elif hasattr(env, 'stop'):
            env.stop()
        elif hasattr(env, 'terminate'):
            env.terminate()


def _process_registry():
    """Look up the live process owner only for execution or cleanup.

    Backend discovery also imports this module in a remote-only installation;
    loading the registry there would require local process and PTY support.
    """
    return import_module("terminal_backends.process_registry").process_registry


def _settle_env_processes(env: Any) -> None:
    """Settle background processes polled through *env* as lost once it is closed: their
    pollers can no longer reach them and would otherwise poll a closed environment forever.
    Called only after a teardown that succeeded or found the sandbox already gone: a failed
    one (Modal's sync-back raising before terminate) may leave the sandbox and its processes
    running and reachable."""
    process_registry = _process_registry()
    # WARNING, not _quiet's DEBUG: a failed settle leaves pollers spinning on a closed env.
    with _quiet("settling processes of a closed environment failed", level=logging.WARNING):
        settled = process_registry.settle_env_closed(env)
        if settled:
            logger.info("Marked %d background process(es) lost: their environment was closed", settled)


def _teardown_env(env: Any, task_id: Hashable, *, force_remove: Optional[bool] = None, done_msg: str = "Cleaned up inactive environment for task: %s", stop_idle: bool = False) -> None:
    """``_cleanup_env`` (or, with *stop_idle*, the backend's ``stop_idle``) plus outcome logging.
    A 404/"not found" error means the sandbox is already gone — logged at info."""
    try:
        if stop_idle:
            # Suspending can sync back or snapshot too: same owning-profile scope as _cleanup_env.
            with owner_scope(env):
                env.stop_idle()
        else:
            _cleanup_env(env, force_remove=force_remove)
        logger.info(done_msg, task_id)
    except Exception as e:
        error_str = str(e)
        if "404" in error_str or "not found" in error_str.lower():
            logger.info("Environment for task %s already cleaned up", task_id)
        else:
            logger.warning("Error cleaning up environment for task %s: %s", task_id, e)
            return
    _settle_env_processes(env)


def _clear_file_ops_cache(task_id: Hashable) -> None:
    """Invalidate the file_ops cache entry so ShellFileOperations can't reference a dead sandbox."""
    try:
        from tools.file_tools import clear_file_ops_cache
        clear_file_ops_cache(task_id)
    except ImportError:
        pass


def _unregister_env(task_id: str):
    """Pop *task_id* from the env cache, activity map and creation locks; return
    the env (or None). Callers run the (slow) teardown OUTSIDE the lock —
    Modal/Docker teardown can block 10-15s and would stall every concurrent
    terminal/file tool call."""
    from tools.terminal_tool import (
        _active_environments, _creation_locks, _creation_locks_lock, _env_lock,
        _last_activity,
    )
    with _env_lock:
        env = _active_environments.pop(task_id, None)
        _last_activity.pop(task_id, None)
    with _creation_locks_lock:
        _creation_locks.pop(task_id, None)
    return env


@contextmanager
def _call_in_flight(*keys: Optional[str]):
    """Hold the env cached under *keys* against the idle reaper for the duration of a call.

    Only background processes on workspace keys refresh ``_last_activity`` mid-run, so a
    foreground command longer than ``lifetime_seconds`` had its sandbox reaped out from under
    it. Refcounted (parallel calls share a key); exit restamps, so the idle countdown starts at
    call end.
    """
    from tools.terminal_tool import _calls_in_flight, _env_lock, _last_activity
    held = [k for k in dict.fromkeys(keys) if k]
    with _env_lock:
        for k in held:
            _calls_in_flight[k] = _calls_in_flight.get(k, 0) + 1
    try:
        yield
    finally:
        with _env_lock:
            now = time.time()
            for k in held:
                left = _calls_in_flight.pop(k) - 1
                if left:
                    _calls_in_flight[k] = left
                if k in _last_activity:
                    _last_activity[k] = now


def _cleanup_inactive_envs(lifetime_seconds: int = 300):
    """Clean up environments that have been inactive for longer than lifetime_seconds."""
    from tools.terminal_tool import (
        _active_environments, _calls_in_flight, _creation_locks, _creation_locks_lock, _env_lock,
        _last_activity,
    )
    current_time = time.time()

    # Sandboxes with active background processes stay alive (refresh activity). Match the
    # environment key or object, never the spawning owner id: the key is ``session:<id>``,
    # a workspace digest or ``default``, while ``owner_task_id`` is the raw task id.
    try:
        process_registry = _process_registry()
        for task_id in list(_last_activity.keys()):
            # A hosted sandbox is keyed by its identity, not the environment its processes were
            # spawned through: also keep it while any process it hosts is still running.
            if (process_registry.has_running_in_env(task_id, _active_environments.get(task_id))
                    or _hosts_running_process(process_registry, task_id)):
                _last_activity[task_id] = current_time
    except ImportError:
        pass

    # Phase 1: collect stale entries and remove them from tracking dicts while
    # holding the lock.  Do NOT call env.cleanup() inside the lock -- Modal and
    # Docker teardown can block for 10-15s, which would stall every concurrent
    # terminal/file tool call waiting on _env_lock.
    envs_to_stop = []  # list of (task_id, env) pairs

    with _env_lock:
        for task_id, last_time in list(_last_activity.items()):
            if target_lifecycle._active_turns_for_environment_key(task_id) > 0:
                # An active tool or overlapping logical turn owns this runtime.
                # Refresh activity so it gets a complete idle window afterward.
                _last_activity[task_id] = current_time
                continue
            if task_id in _calls_in_flight:
                # A key with a foreground call in flight is busy, however old its stamp.
                continue
            tracked_env = _active_environments.get(task_id)
            effective_lifetime = getattr(
                tracked_env, "_hermes_lifetime_seconds", lifetime_seconds,
            )
            if current_time - last_time > effective_lifetime:
                envs_to_stop.append((task_id, _active_environments.pop(task_id, None)))
                _last_activity.pop(task_id, None)

        # Also purge per-task creation locks for cleaned-up tasks
        with _creation_locks_lock:
            for task_id, _ in envs_to_stop:
                _creation_locks.pop(task_id, None)

    # Phase 2: stop the actual sandboxes OUTSIDE the lock so other tool calls
    # are not blocked while Modal/Docker sandboxes shut down.
    for task_id, env in envs_to_stop:
        if env is not None:
            _clear_file_ops_cache(task_id)
            if _suspends_when_idle(env, task_id):
                # Persistent per-workspace container or a hosted agent's sandbox: suspend it (state
                # kept, resumed on next use) rather than destroy it, which only an explicit cleanup does.
                _teardown_env(env, task_id, stop_idle=True)
            else:
                _teardown_env(env, task_id)

    target_lifecycle._cleanup_retired_environments(min_age_seconds=60.0, require_idle=True)

def _hosts_running_process(registry: Any, key: Hashable) -> bool:
    """Whether a still-running background process lives in the hosted sandbox cached under *key*.
    A hosted sandbox is keyed by its identity, which its processes carry as ``sandbox_key``, so
    they are matched by that key as well as by environment object (``has_running_in_env``):
    stopping the sandbox would kill them."""
    return _is_sandbox_key(key) and registry._any_running(lambda s: s.sandbox_key == key)


def _suspends_when_idle(env: Any, key: Hashable) -> bool:
    """A hosted sandbox is always suspended, never destroyed for idleness (``stop_idle`` is part of
    the required hosted interface); a workspace container is when its backend can."""
    return _is_sandbox_key(key) or (_is_workspace_key(key) and callable(getattr(env, "stop_idle", None)))


def _is_sandbox_key(key: Hashable) -> bool:
    """A hosted agent's sandbox key (``terminal_backends.hosted_scope.SandboxIdentity.key``)."""
    return str(key or "").startswith("sandbox:")


def _is_workspace_key(key: Hashable) -> bool:
    """A persistent Docker key bound to one session workspace (``<base>:ws:<digest>``)."""
    return ":ws:" in str(key or "")


def get_active_env(task_id: str, target: Optional[str] = None):
    """Return the active BaseEnvironment for *task_id*, or None."""
    from terminal_backends.hosted_scope import admit_env, hosted_scope
    resolution = _tt.task_execution_target(task_id, target)
    lookup = _tt._environment_scope_key(
        _tt._resolve_container_task_id(task_id, config=resolution.config),
        resolution,
    )
    raw_lookup = _tt._environment_scope_key(task_id, resolution)
    with _tt._env_lock:
        if hosted_scope() is not None:
            return admit_env(_tt._active_environments.get(lookup))
        return _tt._active_environments.get(lookup) or _tt._active_environments.get(raw_lookup)


def ensure_task_env(
    task_id: Optional[str] = None,
    target: Optional[str] = None,
):
    """Lazily create and cache the sandbox environment for *task_id*.

    This is used by non-terminal consumers such as ``vision_analyze``. It must
    resolve and stamp the same named-target identity as ``terminal_tool``;
    otherwise a first-use image read can create an unscoped environment that a
    later terminal call cannot find or safely reuse.
    """
    try:
        resolution = _tt.task_execution_target(task_id, target)
        config = (
            _tt._get_env_config(dict(resolution.config))
            if resolution.named else _tt._get_env_config()
        )
    except (ValueError, OSError) as exc:  # best-effort bring-up
        logger.warning("Lazy environment target resolution failed: %s", exc)
        return None

    env_type = config["env_type"]
    if env_type == "local":
        return None

    raw_task_id = task_id or "default"
    base_task_id = _tt._resolve_container_task_id(raw_task_id, config=config)
    effective_task_id = _tt._environment_scope_key(base_task_id, resolution)
    raw_environment_key = _tt._environment_scope_key(raw_task_id, resolution)
    backend_task_id = resolution.backend_task_id(base_task_id)

    def _find_existing():
        with _tt._env_lock:
            for key in (effective_task_id, raw_environment_key):
                candidate = _tt._active_environments.get(key)
                if target_lifecycle._environment_matches_target(candidate, resolution):
                    _tt._last_activity[key] = time.time()
                    return key, candidate
        return None, None

    _, existing = _find_existing()
    if existing is not None:
        return existing

    overrides = _tt.resolve_task_overrides(task_id, config=config)
    image_key = {
        "docker": "docker_image", "singularity": "singularity_image",
        "modal": "modal_image", "daytona": "daytona_image",
    }.get(env_type)
    image = (overrides.get(image_key) or config[image_key]) if image_key else ""

    cwd_override = (
        overrides.get("cwd")
        if (
            not resolution.named
            or (resolution.is_default and resolution.backend != "ssh")
        )
        else None
    )
    cwd = cwd_override or _tt.get_session_cwd(
        _tt.session_cwd_key(task_id), _resolution=resolution,
    ) or config["cwd"]
    cwd = _apply_task_cwd_override(config, cwd, cwd_override)
    host_cwd = _tt._resolve_task_host_cwd(config, task_id)
    if env_type in _CONTAINER_BACKENDS and _is_unusable_container_cwd(cwd):
        cwd = "/workspace" if host_cwd else config["cwd"]

    _tt._start_cleanup_thread()
    with _tt._creation_locks_lock:
        task_lock = _tt._creation_locks.setdefault(
            effective_task_id, threading.Lock(),
        )

    with task_lock:
        _, existing = _find_existing()
        if existing is not None:
            return existing

        with _tt._env_lock:
            stale_key = (
                effective_task_id
                if effective_task_id in _tt._active_environments
                else raw_environment_key
            )
            stale_env = _tt._active_environments.get(stale_key)
        try:
            target_lifecycle._prepare_environment_replacement(
                stale_env,
                stale_key,
                target_name=resolution.target,
            )
        except target_lifecycle._EnvironmentReplacementError as exc:
            logger.warning("Lazy environment replacement blocked: %s", exc)
            return None

        try:
            container_config, ssh_config, local_config = (
                target_lifecycle._build_environment_constructor_configs(
                    config, resolution, base_task_id,
                )
            )
            new_env = _create_configured_env(
                config, resolution=resolution,
                env_type=env_type,
                image=image,
                cwd=cwd,
                timeout=config["timeout"],
                ssh_config=ssh_config,
                container_config=container_config,
                local_config=local_config,
                task_id=backend_task_id,
                host_cwd=host_cwd,
                session_scoped=_tt._docker_environment_is_session_scoped(
                    config,
                    raw_task_id,
                    base_task_id,
                ),
            )
            target_lifecycle._record_environment_lifetime(new_env, config)
            target_lifecycle._record_environment_target(new_env, resolution)
        except Exception as exc:
            logger.warning(
                "Lazy %s environment init failed for task %s: %s",
                env_type, effective_task_id, exc, exc_info=True,
            )
            return None

        publish_error = None
        if resolution.named:
            try:

                live_resolution = (
                    resolution
                    if execution_targets.execution_target_config_is_frozen()
                    else execution_targets.resolve_live_execution_target(target)
                )
                if live_resolution.security_scope != resolution.security_scope:
                    publish_error = (
                        f"Execution target {resolution.target!r} changed while "
                        "its environment was being created."
                    )
            except (ValueError, OSError) as exc:
                publish_error = str(exc)

        if publish_error is not None:
            target_lifecycle._cleanup_environment_resource(
                new_env,
                force_remove=True,
                preserve_storage=target_lifecycle._environment_has_stable_storage(new_env),
            )
            logger.warning("Lazy environment publish failed: %s", publish_error)
            return None

        replaced_envs = []
        with _tt._env_lock:
            current = _tt._active_environments.get(effective_task_id)
            if current is not None and current is not new_env:
                replaced_envs.append((effective_task_id, current))
            if raw_environment_key != effective_task_id:
                raw_env = _tt._active_environments.get(raw_environment_key)
                if (
                    raw_env is not None
                    and raw_env is not new_env
                    and not target_lifecycle._environment_matches_target(raw_env, resolution)
                ):
                    _tt._active_environments.pop(raw_environment_key, None)
                    _tt._last_activity.pop(raw_environment_key, None)
                    replaced_envs.append((raw_environment_key, raw_env))
            _tt._active_environments[effective_task_id] = new_env
            _tt._last_activity[effective_task_id] = time.time()

        seen_replaced = set()
        for replaced_key, replaced_env in replaced_envs:
            if id(replaced_env) in seen_replaced:
                continue
            seen_replaced.add(id(replaced_env))
            target_lifecycle._retire_replaced_environment(replaced_env, replaced_key)

        logger.info(
            "%s environment lazily initialized for task %s",
            env_type, effective_task_id,
        )
        return new_env


def is_persistent_env(task_id: str, target: Optional[str] = None) -> bool:
    """Return True if the active environment for task_id is configured for
    cross-turn persistence (``persistent_filesystem=True``).

    Used by the agent loop to skip per-turn teardown for backends whose whole
    point is to survive between turns (docker with ``container_persistent``,
    daytona, modal, etc.). Non-persistent backends (e.g. Morph) still get torn
    down at end-of-turn to prevent leakage. The idle reaper
    (``_cleanup_inactive_envs``) handles persistent envs once they exceed
    ``terminal.lifetime_seconds``.

    Session-scoped docker containers (per-session isolation mode) also count
    as persistent HERE: their lifetime is the SESSION, not the turn — they
    are removed by ``AIAgent.close()`` → ``cleanup_vm`` at session teardown
    and by the idle reaper, not per-turn.
    """
    env = get_active_env(task_id, target=target)
    if env is None:
        return False
    if getattr(env, "_session_scoped", False):
        return True
    return _environment_is_persistent(env)


def drain_teardown_workers(timeout: float = 15.0) -> None:
    """At exit, wait for teardowns still running on worker threads, each drain bounded by *timeout*.

    Cleanups a garbage-collected env handed to a worker go first: a docker env's cleanup starts its
    own teardown worker, which the docker drain must still see. Workers of envs the idle reaper
    already detached are in no registry, only in docker's drain (#86317).
    """
    with _quiet("finalizer drain raised on exit"):
        if not wait_for_finalizers(timeout=timeout):
            logger.warning("Exit drain: a collected environment's cleanup was still running after %.0fs; "
                           "its sync-back or snapshot may be lost", timeout)
    if "terminal_backends.docker" in sys.modules:
        with _quiet("teardown drain raised on exit"):
            sys.modules["terminal_backends.docker"].DockerEnvironment.wait_for_all_teardowns(timeout=timeout)


def cleanup_all_environments():
    """Clean up ALL active environments (process exit). Use with caution."""
    from tools.terminal_tool import _active_environments
    # A command still running when the host exits would outlive it in its own process group.
    kill_live_foreground_processes()
    # ...and one that already exited may have left a daemonized descendant in its scope.
    from terminal_backends.local import stop_foreground_scopes  # health: allow PLC0415 -- host-exit only; the lifecycle module must import without the local backend (a remote-only terminal loads just its own backend)
    stop_foreground_scopes()
    task_ids = list(_active_environments.keys())
    cleaned = 0

    for task_id in task_ids:
        try:
            cleanup_vm(task_id)
            cleaned += 1
        except Exception as e:
            logger.error("Error cleaning %s: %s", task_id, e, exc_info=True)

    cleaned += target_lifecycle._cleanup_retired_environments(min_age_seconds=0.0, require_idle=False)
    if cleaned > 0:
        logger.info("Cleaned %d environments", cleaned)
    return cleaned


def cleanup_vm(
    task_id: Hashable,
    *,
    force_remove: bool = False,
    preserve_persistent: bool = False,
    target: Optional[str] = None,
    include_collapsed: bool = False,
):
    """Manually clean up a specific environment by task_id.

    *force_remove* (default False) is forwarded to backends that accept it
    — currently only ``DockerEnvironment``. ``preserve_persistent`` is used
    by per-turn cleanup to keep each persistent named sibling live while
    removing only non-persistent targets. The default of False matches
    session-lifecycle semantics: this function is called from
    ``AIAgent.close()`` (TUI session close, gateway session teardown) and the
    per-turn cleanup branch for non-persistent envs, both of which should
    honor the user's persist-mode preference. Stopping the container here
    would defeat the "ONE long-lived container shared across sessions"
    contract — exactly the bug Ben reported when the container was killed
    on every TUI session close.

    Pass ``force_remove=True`` for actual user-initiated teardown
    (e.g. ``/reset``-style flows that haven't been wired yet, or future
    "destroy my sandbox" commands).

    The idle reaper passes the env through ``env.cleanup()`` directly (not
    via this function), so persist-mode idle envs are similarly no-op'd —
    only the orphan reaper at next startup reclaims them.
    """
    from terminal_backends.hosted_scope import current_sandbox_key
    if sandbox := current_sandbox_key():
        # A hosted agent's sandbox is shared by all its sessions and outlives each of them (the idle
        # reaper and the backend's own suspend end it): a session's teardown releases nothing, and an
        # explicit teardown reaches only this agent's sandbox, never an environment its task id names.
        if not force_remove:
            return
        task_id = sandbox
    keys = _cleanup_keys(task_id, target, include_collapsed)

    active_process_keys = set()
    if preserve_persistent:
        try:

            active_process_keys = {
                key for key in keys
                if _process_registry().has_active_processes(key)
            }
        except Exception:
            logger.debug(
                "Failed to inspect active processes before cleanup",
                exc_info=True,
            )

    envs = []
    removed_keys = []
    with _tt._env_lock:
        for key in keys:
            existing = _tt._active_environments.get(key)
            if key in active_process_keys:
                continue
            if (
                preserve_persistent
                and existing is not None
                and _environment_is_persistent(existing)
            ):
                continue
            env = _tt._active_environments.pop(key, None)
            _tt._last_activity.pop(key, None)
            removed_keys.append(key)
            if env is not None:
                envs.append((key, env))

    # Clean up per-task creation lock
    with _tt._creation_locks_lock:
        for key in removed_keys:
            _tt._creation_locks.pop(key, None)

    # Invalidate stale file_ops cache entry
    for key in removed_keys:
        _clear_file_ops_cache(key)

    for key in keys:
        target_lifecycle._cleanup_retired_environments(
            task_key=key,
            min_age_seconds=0.0,
            require_idle=preserve_persistent,
        )

    if not envs:
        return

    for key, env in envs:
        _teardown_env(env, key, force_remove=force_remove, done_msg="Manually cleaned up environment for task: %s")


def _evict_environment_for_task(
    task_id: Optional[str], target: Optional[str] = None,
) -> None:
    """Drop any cached environment for *task_id* (and its collapsed key).

    Used when a backend reports an infrastructure failure: keeping the dead
    env cached would make every subsequent call fail against a stale
    connection, defeating automatic recovery.
    """
    resolution = _tt._target_resolution(target)
    config = (
        _tt._get_env_config(dict(resolution.config))
        if resolution.named else _tt._get_env_config()
    )
    from terminal_backends.hosted_scope import hosted_scope
    raw_task_id = task_id or "default"
    base_task_id = _tt._resolve_container_task_id(raw_task_id, config=config)
    keys = {_tt._environment_scope_key(base_task_id, resolution)}
    if hosted_scope() is None:  # a hosted scope evicts only its own sandbox
        keys.add(_tt._environment_scope_key(raw_task_id, resolution))
    evicted = []
    seen = set()
    with _tt._env_lock:
        for key in keys:
            env = _tt._active_environments.pop(key, None)
            _tt._last_activity.pop(key, None)
            if env is not None and id(env) not in seen:
                seen.add(id(env))
                evicted.append((key, env))
    for key, env in evicted:
        _teardown_env(env, key, done_msg="Evicted degraded environment for task: %s")


def get_environment_for_target_scope(
    task_id: str, target: str, runtime_scope: str,
):
    """Find the active/retired environment that produced a scoped result."""
    raw = task_id or "default"
    try:
        resolution = _tt._target_resolution(target)
        collapsed = _tt._resolve_container_task_id(
            raw,
            config=resolution.config,
        )
    except ValueError:
        collapsed = _tt._resolve_container_task_id(raw)
    bases = {
        _tt._profile_scoped_task_key(raw),
        _tt._profile_scoped_task_key(collapsed),
        _tt._profile_scoped_task_key("default"),
    }

    def _matches(key: Hashable, env: Any) -> bool:
        belongs = key in bases or (
            isinstance(key, tuple) and len(key) == 2 and key[0] in bases
        )
        return bool(
            belongs
            and getattr(env, "_hermes_target_name", None) == target
            and getattr(env, "_hermes_target_scope", None) == runtime_scope
        )

    with _tt._env_lock:
        for key, env in _tt._active_environments.items():
            if _matches(key, env):
                return env
    with _tt._retired_environments_lock:
        for key, env, _retired_at in _tt._retired_environments:
            if _matches(key, env):
                return env
    return None


def _cleanup_keys(task_id, target, include_collapsed):
    # Direct tuple keys are used by global/idle cleanup. For a raw task,
    # omitted target cleans every target scope owned by that exact raw key;
    # an explicit target cleans exactly that scope. Do not collapse arbitrary
    # subagent ids to "default" here: legacy cleanup_vm(child_id) never tore
    # down the parent's shared environment, and doing so in named mode would
    # let a delegate's close race/disrupt its parent.
    if isinstance(task_id, tuple):
        keys = [task_id]
    elif target is None:
        try:
            resolution = _tt._target_resolution(None)
            scoped_task_id = resolution.scope_task_key(task_id)
            collapsed_task_id = _tt._resolve_container_task_id(
                str(task_id),
                config=resolution.config,
            )
            scoped_collapsed_task_id = resolution.scope_task_key(collapsed_task_id)
        except ValueError:
            scoped_task_id = task_id
            collapsed_task_id = task_id
            scoped_collapsed_task_id = task_id
        matching_task_ids = {task_id, scoped_task_id}
        if include_collapsed:
            matching_task_ids.update({
                collapsed_task_id, scoped_collapsed_task_id,
            })
        with _tt._env_lock:
            keys = [
                key for key in _tt._active_environments
                if key in matching_task_ids
                or (
                    isinstance(key, tuple) and len(key) == 2
                    and key[0] in matching_task_ids
                )
            ]
        if not keys:
            keys = [task_id]
    else:
        resolution = _tt._target_resolution(target)
        if resolution.named:
            keys = [resolution.environment_key(task_id)]
        else:
            keys = [task_id]

    return keys


# These collaborators also import this module; resolve their attributes only at call time.
from terminal_backends import backends
from tools import execution_targets
from tools import terminal_tool as _tt
from tools import terminal_tool_target_lifecycle as target_lifecycle
