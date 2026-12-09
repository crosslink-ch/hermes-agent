"""Invocation lifetimes through TheChat intake, durable replay and the real busy/drain paths."""
import asyncio
import threading
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import get_image_cache_dir
from gateway.platforms.event import ProcessingOutcome
from gateway.platforms.thechat import TheChatAdapter
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_results import execution_result
from tests.e2e.test_gateway_core_session_flows import wait_for_adapter_idle, write_minimal_gateway_config
from tests.e2e.test_thechat_queue_lifecycle import RecordingTheChatClient, thechat_event
from tests.waiting import async_wait_until

pytestmark = pytest.mark.asyncio


class ControlledTurns:
    """Stand in for the model worker, not the adapter, runner or authority."""
    _supports_active_turn_redirect = True

    def __init__(self):
        self.messages = []
        self.releases = [threading.Event() for _ in range(3)]
        self.results = [{}, {}, {}]
        self.inputs = []

    def steer(self, text):
        self.inputs.append(('steer', text))
        return True

    def redirect(self, text):
        self.inputs.append(('redirect', text))
        return True

    def run(self, ctx):
        index = len(self.messages)
        self.messages.append(ctx.message)
        ctx.agent_holder[0] = self
        assert self.releases[index].wait(20), 'test did not release model turn'
        result = {'final_response': f'response {index}', 'messages': [], **self.results[index]}
        execution_result.get()['result'] = ctx.result_holder[0] = result
        return result


@asynccontextmanager
async def conversation(monkeypatch, mode):
    write_minimal_gateway_config()
    config = PlatformConfig(enabled=True, token='test-token', typing_indicator=False)
    runner = GatewayRunner(GatewayConfig(platforms={Platform.THECHAT: config}))
    runner._is_user_authorized = lambda source, **_: True
    runner._busy_input_mode, runner._busy_text_mode = mode, 'interrupt'
    runner._post_turn_goal_continuation = AsyncMock()
    adapter = TheChatAdapter(config)
    adapter.gateway_runner = runner
    client = adapter._client = RecordingTheChatClient()
    runner.adapters[Platform.THECHAT] = adapter
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='folded')
    runner._wire_adapter_handlers(adapter)
    turns = ControlledTurns()
    monkeypatch.setattr(TurnRunner, 'run_sync', lambda worker: turns.run(worker._ctx))

    async def send(name, **extra):
        await adapter._handle_platform_event({**thechat_event(
            invocation_id=f'inv-{name}', message_id=f'msg-{name}', text=name), **extra})

    try:
        await send('owner')
        await async_wait_until(lambda: turns in runner._snapshot_running_agents().values(), timeout=10,
                               what='restored owner turn to accept live input')
        yield adapter, send, turns, client
    finally:
        for release in turns.releases:
            release.set()
        await wait_for_adapter_idle(adapter, timeout=15)
        authority.persistence.close()


def terminals(client, name):
    prefix = f'/hermes-platform/invocations/inv-{name}/'
    return [path.removeprefix(prefix) for path, _ in client.posts
            if path.startswith(prefix) and path.endswith(('/completed', '/failed', '/cancelled'))]


def assert_terminal(client, name, status):
    assert terminals(client, name) == [status], f'expected exactly one inv-{name}/{status}'


@pytest.mark.parametrize(('mode', 'verb'), [('steer', 'steer'), ('interrupt', 'redirect')])
async def test_folded_message_completes_once_with_owner(monkeypatch, mode, verb):
    async with conversation(monkeypatch, mode) as (adapter, send, turns, client):
        owner = adapter._event_contexts['msg-owner']['event']
        await send('folded')
        assert [(v, t.splitlines()[-1]) for v, t in turns.inputs] == [(verb, 'folded')]
        assert terminals(client, 'folded') == []
        turns.releases[0].set()
        await wait_for_adapter_idle(adapter)
        assert_terminal(client, 'owner', 'completed')
        assert_terminal(client, 'folded', 'completed')
        await adapter.on_processing_complete(owner, ProcessingOutcome.SUCCESS)
        assert_terminal(client, 'folded', 'completed')
        assert_terminal(client, 'owner', 'completed')
        assert turns.messages == ['owner']
        assert not adapter._contexts and not adapter._event_contexts


async def test_queue_mode_completes_each_message_on_its_own_turn(monkeypatch):
    async with conversation(monkeypatch, 'queue') as (adapter, send, turns, client):
        await send('queued')
        turns.releases[0].set()
        await async_wait_until(lambda: len(turns.messages) == 2 and terminals(client, 'owner'),
                               timeout=10, what='queued turn to run after owner completion')
        assert terminals(client, 'queued') == []
        turns.releases[1].set()
        await wait_for_adapter_idle(adapter)
        assert turns.messages == ['owner', 'queued']
        assert_terminal(client, 'owner', 'completed')
        assert_terminal(client, 'queued', 'completed')


@pytest.mark.parametrize(('result', 'status'), [({'failed': True}, 'failed'), ({'interrupted': True}, 'cancelled')])
async def test_folded_message_inherits_unsuccessful_turn(monkeypatch, result, status):
    async with conversation(monkeypatch, 'queue') as (adapter, send, turns, client):
        # An authority-drained turn gets its actual model outcome from the producer bracket.
        await send('queued')
        turns.results[1] = result
        turns.releases[0].set()
        runner = adapter.gateway_runner
        await async_wait_until(lambda: len(turns.messages) == 2 and turns in runner._snapshot_running_agents().values(),
                               timeout=10, what='queued turn to accept steer')
        runner._busy_input_mode = 'steer'
        await send('folded')
        await async_wait_until(lambda: turns.inputs, timeout=10, what='queued turn to receive steer')
        assert turns.inputs[-1][1].endswith('\nfolded')
        turns.releases[1].set()
        await wait_for_adapter_idle(adapter)
        assert_terminal(client, 'queued', status)
        assert_terminal(client, 'folded', status)


async def test_model_failure_is_not_masked_by_delivery_of_error_reply(monkeypatch):
    async with conversation(monkeypatch, 'steer') as (adapter, send, turns, client):
        await send('folded')
        turns.results[0]['failed'] = True
        turns.releases[0].set()
        await wait_for_adapter_idle(adapter)
        # The opener's existing adapter hook records successful delivery of the diagnostic.
        assert_terminal(client, 'owner', 'completed')
        assert_terminal(client, 'folded', 'failed')


async def test_leftover_steer_waits_for_the_next_turn(monkeypatch):
    async with conversation(monkeypatch, 'steer') as (adapter, send, turns, client):
        await send('consumed')
        await send('late')
        # Only the last steer was still in the agent buffer at finalization.
        turns.results[0]['pending_steer'] = turns.inputs[-1][1]
        turns.results[1]['failed'] = True  # distinguish the carry-over's outcome from the opener's
        turns.releases[0].set()
        await async_wait_until(lambda: len(turns.messages) == 2, timeout=10, what='late steer to run')
        assert turns.messages[1].endswith('\nlate')
        assert terminals(client, 'late') == []
        turns.releases[1].set()
        await wait_for_adapter_idle(adapter)
        assert_terminal(client, 'late', 'failed')
        assert_terminal(client, 'consumed', 'completed')


async def test_photos_merged_before_admission_complete_with_burst(monkeypatch):
    async with conversation(monkeypatch, 'queue') as (adapter, send, turns, client):
        monkeypatch.setattr(adapter.gateway_runner, '_decide_image_input_mode', lambda **_: 'native')
        image = get_image_cache_dir() / 'burst.png'
        image.write_bytes(b'\x89PNG\r\n\x1a\n')
        monkeypatch.setattr(adapter, '_download_inbound_attachments', AsyncMock(
            return_value=([str(image)], ['image/png'], ['image'])))
        await asyncio.gather(send('photo1', attachments=[{}]), send('photo2', attachments=[{}]))
        turns.releases[0].set()
        await async_wait_until(lambda: len(turns.messages) == 2, timeout=10, what='merged photo turn')
        assert not terminals(client, 'photo2')
        turns.releases[1].set()
        await wait_for_adapter_idle(adapter)
        assert_terminal(client, 'photo1', 'completed')
        assert_terminal(client, 'photo2', 'completed')
        assert len(turns.messages) == 2
