"""The TMS, offline: an `httpx.MockTransport` that behaves as the sandbox did when probed, and can
fail on demand."""

from __future__ import annotations

import json
from typing import Any

import httpx


class FakeTms:
    def __init__(self, count: int = 1) -> None:
        self.awbs = [f"DLV{i:04d}" for i in range(1, count + 1)]
        self.shipments: dict[str, dict[str, Any]] = {
            awb: {
                "awb": awb,
                "payment_mode": "COD",
                "address": {
                    "line1": "old",
                    "landmark": None,
                    "city": "Mumbai",
                    "pincode": "400013",
                },
                "next_attempt": None,
                "opted_out": False,
                "timeline": [{"event": "DELIVERY_FAILED"}],
            }
            for awb in self.awbs
        }
        self.calls: list[tuple[str, str]] = []
        self._faults: list[tuple[str, str]] = []

    def fail_next(self, method: str, fault: str) -> None:
        """The next `method` call gets `fault`: "500", "429", "timeout" (nothing applied) or
        "lost" (applied, but the response never arrives)."""
        self._faults.append((method, fault))

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def writes(self) -> list[str]:
        return [path for method, path in self.calls if method == "POST"]

    def _handle(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        self.calls.append((method, path))
        fault = ""
        if self._faults and self._faults[0][0] == method:
            fault = self._faults.pop(0)[1]
        if fault == "500":
            return _error(500, "FLAKY")
        if fault == "429":
            return httpx.Response(429, headers={"Retry-After": "7"})
        if fault == "timeout":
            raise httpx.ConnectTimeout("timeout", request=request)
        response = self._route(request)
        if fault == "lost":
            raise httpx.ReadTimeout("lost", request=request)
        return response

    def _route(self, request: httpx.Request) -> httpx.Response:
        parts = request.url.path.strip("/").split("/")[1:]
        if parts == ["ndr"]:
            return self._list(request.url.params)
        if parts[0] == "pincodes":
            served = parts[1] != "999999"
            return httpx.Response(200, json={"valid": True, "serviceable": served})
        if parts[0] == "shipments" and parts[1] in self.shipments:
            shipment = self.shipments[parts[1]]
            if len(parts) == 2:
                return httpx.Response(200, json=shipment)
            return self._apply(shipment, parts[2], json.loads(request.content))
        return _error(404, "NOT_FOUND")

    def _list(self, params: httpx.QueryParams) -> httpx.Response:
        awbs = [a for a in self.awbs if params.get("awb") in (None, a)]
        page, size = int(params.get("page", 1)), min(int(params.get("per_page", 50)), 50)
        chunk = awbs[(page - 1) * size : page * size]
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "ndr_id": f"NDR{a}",
                        "awb": a,
                        "brand": "Plum",
                        "reason_code": "CUSTOMER_NOT_REACHABLE",
                        "customer": {"name": "Test", "phone": "9000000001"},
                        "address": {"line1": "old", "city": "Mumbai", "pincode": "400013"},
                    }
                    for a in chunk
                ],
                "next_page": page + 1 if page * size < len(awbs) else None,
            },
        )

    def _apply(self, shipment: dict[str, Any], action: str, body: dict) -> httpx.Response:
        if action == "address":
            if shipment["opted_out"]:
                return _error(409, "OPTED_OUT")
            shipment["address"] = {**body, "landmark": body.get("landmark") or None}
        elif action == "reattempt":
            shipment["next_attempt"] = {"date": body["date"], "slot": body["slot"]}
        elif action == "payment-mode":
            shipment["payment_mode"] = "PREPAID_PENDING"
        elif action == "opt-out":
            shipment["opted_out"] = True
        event = {
            "address": "ADDRESS_UPDATED",
            "reattempt": "REATTEMPT_SCHEDULED",
            "payment-mode": "PAYMENT_LINK_SENT",
            "rto": "RTO_CONFIRMED",
            "opt-out": "CUSTOMER_OPTED_OUT",
        }[action]
        shipment["timeline"].append({"event": event})
        return httpx.Response(200, json={"ok": True})


def _error(status: int, code: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": code, "message": code}})
