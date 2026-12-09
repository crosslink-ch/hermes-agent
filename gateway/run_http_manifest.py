"""Publish connected adapter routes for managed deployments."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gateway.run import GatewayRunner

import asyncio
import json
import logging

logger = logging.getLogger("gateway.run")


class GatewayHttpManifestMixin:
    def _collect_public_http_routes(self: GatewayRunner) -> list[dict]:
        """Return public HTTP routes for currently connected adapters."""
        routes: list[dict] = []
        for platform, adapter in list(self.adapters.items()):
            provider = getattr(adapter, "public_http_routes", None)
            if not callable(provider):
                continue
            try:
                adapter_routes = provider() or []
            except Exception as exc:
                logger.warning(
                    "Failed to collect HTTP routes from %s: %s",
                    platform.value,
                    exc,
                    exc_info=True,
                )
                continue
            if adapter_routes:
                routes.extend(adapter_routes)
        return routes

    def _publish_http_route_manifest(self: GatewayRunner, *, force: bool = False) -> None:
        """Write the live public HTTP route manifest for managed deployments."""
        try:
            from gateway.http_routes import write_route_manifest

            routes = self._collect_public_http_routes()
            signature = json.dumps(
                sorted(routes, key=lambda route: str(route.get("id", ""))),
                sort_keys=True,
                separators=(",", ":"),
            )
            if (
                not force
                and signature == getattr(self, "_http_route_manifest_signature", None)
            ):
                return
            path = write_route_manifest(routes)
            self._http_route_manifest_signature = signature
            logger.debug("Published HTTP route manifest to %s", path)
        except Exception as exc:
            logger.warning("Failed to publish HTTP route manifest: %s", exc, exc_info=True)

    def _start_http_route_manifest_watcher(self: GatewayRunner) -> None:
        """Keep the manifest current for as long as the gateway runs."""
        if not hasattr(self, "_background_tasks"):
            self._background_tasks = set()
        route_manifest_task = asyncio.create_task(self._http_route_manifest_watcher())
        self._background_tasks.add(route_manifest_task)
        route_manifest_task.add_done_callback(self._background_tasks.discard)

    async def _http_route_manifest_watcher(self: GatewayRunner) -> None:
        """Periodically republish routes in case an adapter changes live config."""
        from gateway.run import _float_env
        interval = max(1.0, _float_env("HERMES_HTTP_ROUTES_PUBLISH_INTERVAL", 5.0))
        while self._running:
            await asyncio.sleep(interval)
            self._publish_http_route_manifest()
