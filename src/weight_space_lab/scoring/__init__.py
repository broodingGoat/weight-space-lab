"""The existing diagnostic and functional scorers behind one validated contract.

Legacy code is called, not rewritten, so this migration does not alter frozen
extraction or functional semantics. Fixture receipts also bind the wrapper.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..identity import canonical, digest


@dataclass(frozen=True)
class Response:
    text: str
    token_ids: tuple[int, ...] = ()

    def validate(self) -> None:
        if not isinstance(self.text, str) or len(self.text) > 100_000:
            raise ValueError("Response must be at most 100,000 text characters")
        if len(self.token_ids) > 100_000 or any(type(value) is not int or value < 0 for value in self.token_ids):
            raise ValueError("Invalid response token IDs")


@dataclass(frozen=True)
class ScoreContext:
    split_role: str
    sandbox: Any = None
    validation: dict[str, Any] | None = None


class Scorer(Protocol):
    def validate(self, task: dict[str, Any], ctx: ScoreContext) -> dict[str, Any]: ...
    def score(self, task: dict[str, Any], response: Response, ctx: ScoreContext) -> dict[str, Any]: ...
    def identity(self) -> dict[str, Any]: ...


def authorize(ctx: ScoreContext) -> None:
    if ctx.split_role not in ("selection", "check", "guard"):
        raise PermissionError("Restricted or unknown split refused before extraction or execution")


def identity(kind: str) -> dict[str, Any]:
    from tool import core, evaluate, extraction, value_codec
    paths = [Path(__file__), Path(core.__file__)]
    if kind == "functional":
        paths += [Path(evaluate.__file__), Path(extraction.__file__), Path(value_codec.__file__)]
        from tool import sandbox
        paths += [Path(sandbox.__file__), Path(sandbox.__file__).with_name("sandbox_guest.py")]
    return {"id": kind, "version": 1, "sources": {path.name: digest(path.read_bytes()) for path in paths}}


def receipt(task: dict[str, Any], kind: str, details: dict[str, Any], ctx: ScoreContext) -> dict[str, Any]:
    value = {"valid": True, "task_sha256": digest(canonical(task)), "scorer": identity(kind),
             "sandbox": ctx.sandbox.identity if ctx.sandbox is not None else None, "details": details}
    value["sha256"] = digest(canonical(value))
    return value


def require_receipt(task: dict[str, Any], kind: str, ctx: ScoreContext) -> dict[str, Any]:
    authorize(ctx)
    validation = dict(ctx.validation or {})
    checksum = validation.pop("sha256", None)
    if (validation.get("valid") is not True or checksum != digest(canonical(validation))
            or validation.get("task_sha256") != digest(canonical(task)) or validation.get("scorer") != identity(kind)
            or validation.get("sandbox") != (ctx.sandbox.identity if ctx.sandbox is not None else None)):
        raise ValueError("Known-good/known-bad fixture validation is missing, changed or stale")
    return validation


def diagnostic_metrics(text: str, token_ids: tuple[int, ...]) -> tuple[dict[str, Any], dict[str, Any]]:
    from tool.core import response_metrics
    legacy = response_metrics(text, list(token_ids))
    metrics = {"format_pass": legacy["format"] == "one_python_block",
               "syntax_pass": None if legacy["syntax"] == "not_checked" else legacy["syntax"] == "valid",
               "functional_pass": None, "strict_pass": None,
               "repetition_fraction": legacy["repeated_token_4gram_fraction"]}
    return metrics, legacy


class DiagnosticScorer:
    def identity(self) -> dict[str, Any]:
        return identity("diagnostic")

    def validate(self, task: dict[str, Any], ctx: ScoreContext) -> dict[str, Any]:
        authorize(ctx)
        fixtures = task.get("fixtures", {})
        if not fixtures.get("known_good") or not fixtures.get("known_bad"):
            raise ValueError("Diagnostic scorer requires known-good and known-bad response fixtures")
        checked = []
        for group in ("known_good", "known_bad"):
            for fixture in fixtures[group]:
                response = Response(fixture["text"], tuple(fixture.get("token_ids", [])))
                response.validate()
                metrics, _ = diagnostic_metrics(response.text, response.token_ids)
                expected = fixture.get("expected", {})
                if not expected or set(expected) - set(metrics) or any(metrics[key] != value for key, value in expected.items()):
                    raise ValueError("Diagnostic fixture expectations do not match the existing scorer")
                good = metrics["format_pass"] and metrics["syntax_pass"] is True
                if good != (group == "known_good"):
                    raise ValueError("Diagnostic fixture is mislabeled; syntax/format is not functional correctness")
                checked.append({"group": group, "response_sha256": digest(response.text.encode()), "metrics": metrics})
        return receipt(task, "diagnostic", {"fixtures": checked}, ctx)

    def score(self, task: dict[str, Any], response: Response, ctx: ScoreContext) -> dict[str, Any]:
        require_receipt(task, "diagnostic", ctx)
        response.validate()
        metrics, legacy = diagnostic_metrics(response.text, response.token_ids)
        return {"status": "scored", "metrics": metrics, "legacy": legacy,
                "scope": "Syntax, format and repetition only; functionality and combined strict pass are unmeasured",
                "response_sha256": digest(response.text.encode()), "scorer": self.identity(),
                "fixture_validation_sha256": ctx.validation["sha256"]}


class FunctionalScorer:
    def identity(self) -> dict[str, Any]:
        return identity("functional")

    def validate(self, task: dict[str, Any], ctx: ScoreContext) -> dict[str, Any]:
        from tool.evaluate import validate_oracle
        authorize(ctx)
        oracle = task["oracle"]
        if oracle.get("id") != task["id"] or oracle.get("split") != "development":
            raise ValueError("Functional oracle must bind this task and declare development content")
        if ctx.sandbox is None or not ctx.sandbox.checked:
            raise ValueError("Functional scorer requires a verified sandbox; no host execution fallback")
        validation = validate_oracle(oracle, ctx.sandbox)
        if not validation["valid"]:
            raise ValueError("Known-good/known-bad functional fixtures failed validation")
        return receipt(task, "functional", validation, ctx)

    def score(self, task: dict[str, Any], response: Response, ctx: ScoreContext) -> dict[str, Any]:
        from tool.evaluate import score
        validation = require_receipt(task, "functional", ctx)
        response.validate()
        legacy = score(response.text, task["oracle"], ctx.sandbox, validation["details"])
        metrics = {"functional_pass": legacy["lenient_pass"], "strict_pass": legacy["strict_pass"],
                   "format_pass": legacy["extracted"]["strict"], "syntax_pass": legacy["extracted"]["lenient"]}
        return {"status": legacy["status"], "metrics": metrics, "legacy": legacy,
                "response_sha256": legacy["response_sha256"], "scorer": self.identity(),
                "fixture_validation_sha256": ctx.validation["sha256"]}


REGISTRY: dict[str, Scorer] = {"diagnostic": DiagnosticScorer(), "functional": FunctionalScorer()}


def get_scorer(kind: str) -> Scorer:
    try:
        return REGISTRY[kind]
    except KeyError as exc:
        raise ValueError("Unknown scorer kind; only diagnostic and functional are supported") from exc
