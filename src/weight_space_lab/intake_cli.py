"""Terminal dialogue around the same persisted intake service used headlessly."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .intake import advance, approve, new_session
from .projects import ProjectStore

PROMPTS = {
    "adapter": "Local inherited LoRA adapter directory: ",
    "base": "Local base-model directory: ",
    "task_pack": "Existing task-pack TOML path: ",
    "experiment_id": "New experiment ID: ",
    "max_candidates": "Maximum scoring submissions, including baseline and failures: ",
    "max_gpu_minutes": "GPU-minute limit to record for future execution (no GPU run starts here): ",
}


def add_arguments(commands) -> None:
    parser = commands.add_parser("start", help="Use a configured LLM to draft and review an experiment; model execution is not yet connected")
    parser.add_argument("intent", nargs="?", help="Describe the regression in plain English")
    parser.add_argument("--workspace", type=Path, default=Path("workspaces"))
    parser.add_argument("--resume", metavar="SESSION_ID", help="Continue an existing intake session")
    parser.add_argument("--answer", help="Answer the previous intake clarification")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--task-pack", type=Path)
    parser.add_argument("--id", dest="experiment_id")
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--max-gpu-minutes", type=float)
    parser.add_argument("--plan-only", action="store_true", help="Prepare the plan without asking to create its definition")
    parser.add_argument("--non-interactive", action="store_true", help="Return missing inputs or clarification as JSON; never read stdin")
    parser.add_argument("--create", metavar="SESSION_ID", help="Create the exact previously reviewed definition")
    parser.add_argument("--plan-token", help="Reviewed plan token required by --create")


def run(args) -> dict:
    store = ProjectStore(args.workspace)
    values = {name: str(value.expanduser().resolve()) if isinstance(value, Path) else value
              for name in PROMPTS if (value := getattr(args, name)) is not None}
    if args.create:
        if not args.plan_token or args.intent or args.resume or args.answer or values or args.plan_only:
            raise ValueError("--create requires only the reviewed session, --plan-token and workspace")
        return approve(store, args.create, args.plan_token)
    if args.plan_token or args.resume and args.intent or args.answer and not args.resume:
        raise ValueError("Use --answer with --resume; use --plan-token only with --create")
    interactive = sys.stdin.isatty() and not args.non_interactive

    def ask(prompt: str) -> str:
        try:
            answer = input(prompt).strip()
        except EOFError:
            raise ValueError("Input ended; resume the printed intake session to continue") from None
        if not answer:
            raise ValueError("An explicit answer is required; no default was applied")
        return answer

    if args.resume:
        session_id = args.resume
    else:
        intent = args.intent
        if not intent:
            if not interactive:
                raise ValueError("Supply an experiment description, or run lab start in an interactive terminal")
            intent = ask("Describe the adapter regression or experiment:\n> ")
        session_id = new_session(store, intent)
    print(f"Intake session: {session_id}", file=sys.stderr)
    result = advance(store, session_id, values, args.answer)
    while interactive and result["status"] != "ready_for_review":
        if result["status"] == "needs_clarification":
            answer = ask(result["question"] + "\n> ")
            result = advance(store, session_id, answer=answer)
        else:
            missing = result["missing"]
            supplied = {}
            for name in PROMPTS:
                if name not in missing:
                    continue
                value = ask(PROMPTS[name])
                if name in {"base", "adapter", "task_pack"}:
                    value = str(Path(value).expanduser().resolve())
                elif name == "max_candidates":
                    value = int(value)
                elif name == "max_gpu_minutes":
                    value = float(value)
                supplied[name] = value
            result = advance(store, session_id, supplied)
    if result["status"] != "ready_for_review" or args.plan_only or not interactive:
        return result
    plan = result["plan"]
    print("\nReview the resolved plan:")
    print(json.dumps({key: plan[key] for key in ("proposal", "bindings", "task_counts", "definition", "execution_scope", "assumptions")}, indent=2, ensure_ascii=False))
    print("\nApproval creates the frozen definition only; it does not run generation, diagnostics or edits.")
    if ask("Create this definition? Type 'create' to approve, or 'no' to keep the plan: ").lower() != "create":
        return {**result, "approval": "not_granted"}
    return approve(store, session_id, result["plan_token"])
