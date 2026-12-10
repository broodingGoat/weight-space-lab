"""Locked cumulative API accounting shared by every session in a campaign.

Reservations happen before network access. Unknown/interrupted calls stay charged;
only a completed provider usage receipt can release a conservative reservation.
"""
from __future__ import annotations

import fcntl
import json
import time
import uuid
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .core import atomic_json, digest


def initialize(path: Path, limits: dict[str, Any]) -> dict[str, Any]:
    """Explicit initialization is separate from requests; missing ledgers never reset."""
    required = {"model", "max_requests", "max_input_tokens", "max_output_tokens", "max_usd",
                "input_usd_per_million", "output_usd_per_million"}
    if set(limits) != required or not isinstance(limits["model"], str):
        raise ValueError("Declare model, request/token caps and input/output prices with a USD cap")
    for name in ("max_requests", "max_input_tokens", "max_output_tokens"):
        if type(limits[name]) is not int or limits[name] <= 0:
            raise ValueError("Request/token caps must be positive integers")
    for name in ("max_usd", "input_usd_per_million", "output_usd_per_million"):
        try:
            amount = Decimal(str(limits[name]))
            valid = type(limits[name]) in (int, float, str) and amount.is_finite() and amount > 0
        except InvalidOperation:
            valid = False
        if not valid:
            raise ValueError("USD cap and pinned prices must be positive finite numbers")
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / (path.name + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            raise ValueError("Campaign budget already exists; never reset a ledger")
        value = {"schema_version": 1, "campaign_id": uuid.uuid4().hex, "limits": limits,
                 "limits_sha256": digest(json.dumps(limits, sort_keys=True).encode()), "calls": [], "blocked": False}
        atomic_json(path, value)
    return value


@contextmanager
def transaction(path: Path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("Initialize a cumulative API budget explicitly before requesting Astra")
    with (path.parent / (path.name + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        value = json.loads(path.read_text())
        if value["limits_sha256"] != digest(json.dumps(value["limits"], sort_keys=True).encode()):
            raise ValueError("Campaign limits changed; existing authorization cannot be reset")
        yield value
        atomic_json(path, value)


def usd(limits: dict[str, Any], input_tokens: int, output_tokens: int) -> Decimal:
    return (Decimal(str(limits["input_usd_per_million"])) * input_tokens
            + Decimal(str(limits["output_usd_per_million"])) * output_tokens) / 1_000_000


def reserve(path: Path, model: str, input_bound: int, output_bound: int) -> str:
    if any(type(x) is not int or x < 0 for x in (input_bound, output_bound)):
        raise ValueError("Invalid token reservation")
    with transaction(path) as value:
        limits = value["limits"]
        calls = value["calls"]
        if value["blocked"] or model != limits["model"]:
            raise ValueError("Campaign is blocked or uses a different model")
        used_input = sum(call["charged_input_tokens"] for call in calls)
        used_output = sum(call["charged_output_tokens"] for call in calls)
        cost = usd(limits, used_input + input_bound, used_output + output_bound)
        if (len(calls) >= limits["max_requests"] or used_input + input_bound > limits["max_input_tokens"]
                or used_output + output_bound > limits["max_output_tokens"] or cost > Decimal(str(limits["max_usd"]))):
            raise ValueError("Cumulative Astra request/token/USD budget exhausted")
        call_id = uuid.uuid4().hex
        calls.append({"id": call_id, "reserved_at": time.time(), "status": "reserved_or_uncertain",
                      "reserved_input_tokens": input_bound, "reserved_output_tokens": output_bound,
                      "charged_input_tokens": input_bound, "charged_output_tokens": output_bound})
    return call_id


def settle(path: Path, call_id: str, receipt: dict[str, Any]) -> None:
    usage = receipt.get("usage")
    if receipt.get("status") != "completed" or not isinstance(usage, dict):
        return
    incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
    if any(type(x) is not int or x < 0 for x in (incoming, outgoing)):
        return
    with transaction(path) as value:
        call = next(item for item in value["calls"] if item["id"] == call_id)
        if call["status"] == "settled":
            if (incoming, outgoing) != (call["charged_input_tokens"], call["charged_output_tokens"]):
                raise ValueError("Provider usage changed after settlement")
            return
        if incoming > call["reserved_input_tokens"] or outgoing > call["reserved_output_tokens"]:
            value["blocked"] = True
            call.update(status="usage_exceeded_reservation", charged_input_tokens=max(incoming, call["charged_input_tokens"]),
                        charged_output_tokens=max(outgoing, call["charged_output_tokens"]))
        else:
            call.update(status="settled", charged_input_tokens=incoming, charged_output_tokens=outgoing,
                        response_id=receipt.get("response_id"), settled_at=time.time())


def status(path: Path) -> dict[str, Any]:
    with transaction(path) as value:
        incoming = sum(call["charged_input_tokens"] for call in value["calls"])
        outgoing = sum(call["charged_output_tokens"] for call in value["calls"])
        return {"campaign_id": value["campaign_id"], "requests": len(value["calls"]), "input_tokens": incoming,
                "output_tokens": outgoing, "charged_usd": str(usd(value["limits"], incoming, outgoing)),
                "limits": value["limits"], "blocked": value["blocked"],
                "uncertain_calls": sum(call["status"] == "reserved_or_uncertain" for call in value["calls"])}
