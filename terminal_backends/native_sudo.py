"""Local POSIX native sudo: authentication-only pipe, never shell-command stdin.

Both sudo processes are direct children of Hermes, preserving ppid timestamps.
No shell, snapshot or login rc sees the password; auth output is discarded at the
OS boundary, not redacted after capture. Other transports fail before capture.
"""
from terminal_backends.local import _make_run_env
from terminal_backends.environment_output import _pipe_stdin
from terminal_backends.environment_foreground import (
    _enter_foreground_spawn, _leave_foreground_spawn, _unregister_foreground_spawn,
)
import subprocess
import time

from hermes_cli.process_identity import own_process_groups, release_process_groups
from terminal_backends.sudo import NativeSudoRefused, native_sudo_is_current

_AUTH_TIMEOUT = 15.0


class _NativeChild(subprocess.Popen[str]):
    _hermes_pgid: int
    _hermes_owned_pgid: int | None


def spawn(env, argv, cwd, stdin_data=None, *, authentication=False):

    if not native_sudo_is_current():
        raise NativeSudoRefused("Native sudo was cancelled; command not started.")
    proc = _NativeChild(
        # detached-spawn: ok — owned via own_process_groups right below
        argv, cwd=cwd, env=_make_run_env(env.env), start_new_session=True,
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        stdout=subprocess.DEVNULL if authentication else subprocess.PIPE,
        stderr=subprocess.DEVNULL if authentication else subprocess.STDOUT,
        text=True, encoding="utf-8", errors="strict", close_fds=True,
    )
    proc._hermes_pgid = proc.pid
    # Dies with this process however it dies; LocalEnvironment._wait_for_process (the command) and
    # authenticate() (the auth child) release the group once the wait returns.
    own_process_groups([proc.pid])
    proc._hermes_owned_pgid = proc.pid
    if stdin_data is not None:
        _pipe_stdin(proc, stdin_data)
    return proc


def authenticate(env, argv, password, cwd, timeout):

    if not password or any(c in password for c in "\r\n\x00"):
        raise NativeSudoRefused("Native sudo was cancelled or the password is not a single line.")
    # Validate before spawning; a UnicodeEncodeError must never contain secret text in a tool result.
    try:
        password.encode("utf-8")
    except UnicodeError:
        raise NativeSudoRefused("Native sudo password is not valid UTF-8.") from None
    entered_epoch = _enter_foreground_spawn()
    if entered_epoch is None:
        raise NativeSudoRefused("Native sudo was cancelled; command not started.")
    proc = None
    try:
        try:
            proc = spawn(env, argv, cwd, password + "\n", authentication=True)
        finally:
            fenced = _leave_foreground_spawn(env, proc, entered_epoch)
        password = ""
        deadline = time.monotonic() + min(float(timeout), _AUTH_TIMEOUT)
        while not fenced and native_sudo_is_current() and time.monotonic() < deadline:
            if proc.poll() is not None:
                if proc.returncode == 0:
                    return
                break
            time.sleep(0.05)
        raise NativeSudoRefused("Native sudo authentication failed, timed out or was cancelled.")
    except (OSError, ValueError):
        raise NativeSudoRefused("Native sudo authentication could not be completed.") from None
    finally:
        password = ""
        if proc is not None:
            if proc.poll() is None:
                env._force_kill_process(proc)
            proc.wait()
            if (owned_pgid := getattr(proc, "_hermes_owned_pgid", None)) is not None:
                proc._hermes_owned_pgid = None
                release_process_groups([owned_pgid])
            writer = getattr(proc, "_hermes_stdin_thread", None)
            if writer is not None:
                writer.join(timeout=2)
            _unregister_foreground_spawn(proc)
