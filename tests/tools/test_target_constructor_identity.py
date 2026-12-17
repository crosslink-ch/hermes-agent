"""File-first creation uses the same immutable backend identity as terminal-first."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest_plugins = ["tests.tools.named_target_fixtures"]


@pytest.mark.parametrize(("tool", "args", "opt_in"), [
    ("terminal", {"command": "pwd"}, False),
    ("read_file", {"path": "note.txt"}, False),
    ("execute_code", {"code": "print(42)"}, False),
    ("execute_code", {"code": "print(42)"}, True),
    ("ensure_task_env", {}, False),
])
def test_named_ssh_first_use_honors_sync_policy(
    tool, args, opt_in, isolated_target_state, monkeypatch,
):
    from model_tools import handle_function_call
    from terminal_backends import backends, lifecycle
    from tools import code_kernel_remote
    from tools.execution_targets import set_execution_target_config_source
    from tools.file_operations import ShellFileOperations
    from tools.file_operations_common import ReadResult

    box = {"backend": "ssh", "ssh_host": "fixture.invalid", "ssh_user": "agent", "cwd": "/workspace"}
    if opt_in:
        box["ssh_sync_files"] = True
    set_execution_target_config_source({"terminal": {
        "default_target": "box", "targets": {"box": box},
    }})
    env = SimpleNamespace(cwd="/workspace", cleanup=Mock(),
                          execute=Mock(return_value={"returncode": 0, "output": "OK"}))
    constructor = Mock(return_value=env)
    monkeypatch.setattr(backends, "_SSHEnvironment", constructor)
    monkeypatch.setattr(ShellFileOperations, "read_file", Mock(return_value=ReadResult(content="ok")))
    monkeypatch.setattr(code_kernel_remote, "execute_in_remote_kernel", Mock(return_value={"status": "success"}))

    if tool == "ensure_task_env":
        assert lifecycle.ensure_task_env("owner", target="box") is env
    else:
        result = json.loads(handle_function_call(tool, {**args, "execution_target": "box"}, task_id="owner"))
        assert not result.get("error"), result
        assert result["backend"] == "ssh"
    constructor.assert_called_once()
    assert constructor.call_args.kwargs["sync_files"] is opt_in


@pytest.mark.parametrize("backend", ["ssh", "docker"])
def test_file_first_creation_keeps_named_constructor_identity(tmp_path, monkeypatch, backend):
    from tools import file_tools
    from tools import terminal_tool
    from tools.execution_targets import execution_target_config_scope, resolve_execution_target
    target = {"backend": backend, "cwd": "/workspace"}
    if backend == "ssh":
        target.update(ssh_host="fixture.invalid", ssh_user="agent")
    cfg = {"terminal": {"default_target": "named", "docker_image_pinned": True,
                        "docker_snap_compat": True, "targets": {"named": target}}}
    seen = {}
    def construct(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(cwd="/workspace")
    monkeypatch.setattr(terminal_tool, "_create_environment", construct)
    with execution_target_config_scope(cfg):
        selected = resolve_execution_target("named")
        file_tools._create_terminal_env_for_file_ops("owner", "default", selected, selected.backend_task_id("default"))
    if backend == "ssh":
        assert seen["ssh_config"]["runtime_scope"] == selected.security_scope
    else:
        assert seen["container_config"]["storage_task_id"] == selected.storage_task_id("default")
        assert seen["container_config"]["docker_image_pinned"] is True
        assert seen["container_config"]["docker_snap_compat"] is True
