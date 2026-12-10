"""CPU-only project import and evidence review; execution is deliberately separate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .projects import ProjectStore


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, prog="lab")
    commands = parser.add_subparsers(dest="command", required=True)
    from .intake_cli import add_arguments
    add_arguments(commands)
    importer = commands.add_parser("import", help="Copy frozen legacy evidence into a read-only project")
    importer.add_argument("descriptor", type=Path)
    importer.add_argument("--workspace", type=Path, default=Path("workspaces"))
    context = commands.add_parser("attach-evidence", help="Attach pinned saved investigations without changing an import")
    context.add_argument("descriptor", type=Path)
    context.add_argument("--workspace", type=Path, default=Path("workspaces"))
    traces = commands.add_parser("attach-traces", help="Attach hash-pinned saved NNsight captures; no model loading")
    traces.add_argument("descriptor", type=Path)
    traces.add_argument("--workspace", type=Path, default=Path("workspaces"))
    listing = commands.add_parser("projects", help="List imported projects without loading models")
    listing.add_argument("--workspace", type=Path, default=Path("workspaces"))
    show = commands.add_parser("show", help="Read project metadata or exact imported measurement JSON")
    show.add_argument("project_id")
    show.add_argument("--workspace", type=Path, default=Path("workspaces"))
    show.add_argument("--measurement", action="store_true")
    server = commands.add_parser("serve", help="Open the read-only browser workbench without GPU configuration")
    server.add_argument("--workspace", type=Path, default=Path("workspaces"))
    server.add_argument("--port", type=int, default=8765)
    experiment = commands.add_parser("experiment", help="Create a saved-response experiment from content")
    actions = experiment.add_subparsers(dest="action", required=True)
    create = actions.add_parser("create", help="Freeze task pack, splits and acceptance configuration")
    create.add_argument("descriptor", type=Path)
    create.add_argument("--workspace", type=Path, default=Path("workspaces"))
    scoring = commands.add_parser("score", help="Score saved candidate responses; never calls a model")
    scoring.add_argument("experiment_id")
    scoring.add_argument("--responses", required=True, type=Path)
    scoring.add_argument("--workspace", type=Path, default=Path("workspaces"))
    reporting = commands.add_parser("report", help="Read candidate decisions, task flips and contamination history")
    reporting.add_argument("experiment_id")
    reporting.add_argument("--format", choices=("json", "table"), default="json", help="Table format is available for paired executions")
    reporting.add_argument("--workspace", type=Path, default=Path("workspaces"))
    execution = commands.add_parser("execution", help="Prepare and run pinned paired-context packs")
    execution.add_argument("action", choices=("prepare", "preview", "start", "resume", "cancel", "status", "score", "report", "proposals", "compare"))
    execution.add_argument("target", help="Descriptor path for prepare; execution ID otherwise")
    execution.add_argument("--workspace", type=Path, default=Path("workspaces"))
    execution.add_argument("--plan-token")
    execution.add_argument("--format", choices=("json", "table"), default="json")
    execution.add_argument("--against", help="Incumbent execution ID for compare")
    execution.add_argument("--parent", default="v1", help="Artifact identity for selector proposals")
    api_budget = commands.add_parser("api-budget", help="Initialize or inspect a cumulative Astra campaign budget")
    api_budget.add_argument("action", choices=("init", "status"))
    api_budget.add_argument("ledger", type=Path)
    api_budget.add_argument("--limits", type=Path, help="TOML limits, required only for explicit initialization")
    drafting = commands.add_parser("draft", help="Review intervention plans without loading model weights")
    draft_actions = drafting.add_subparsers(dest="action", required=True)
    draft_preview = draft_actions.add_parser("preview", help="Validate a request file against pinned target evidence")
    draft_preview.add_argument("project_id")
    draft_preview.add_argument("--request", type=Path, required=True)
    draft_preview.add_argument("--workspace", type=Path, default=Path("workspaces"))
    draft_show = draft_actions.add_parser("show", help="Read a saved draft for headless review")
    draft_show.add_argument("draft_id")
    draft_show.add_argument("--workspace", type=Path, default=Path("workspaces"))
    describe = commands.add_parser("describe-probe", help="Attach a TOML reading guide without changing executed inputs")
    describe.add_argument("job_id")
    describe.add_argument("descriptor", type=Path)
    describe.add_argument("--workspace", type=Path, default=Path("workspaces"))
    interpret = commands.add_parser("interpret-probe", help="Preview or explicitly request fresh-context commentary")
    interpret.add_argument("job_id")
    interpret.add_argument("--workspace", type=Path, default=Path("workspaces"))
    interpret.add_argument("--run", action="store_true", help="Make one bounded local model request; no experiment execution")
    args = parser.parse_args(argv)
    try:
        if args.command == "api-budget":
            from tool import programmer_budget
            if args.action == "init":
                if args.limits is None:
                    raise ValueError("Budget initialization requires --limits TOML")
                import tomllib
                result = programmer_budget.initialize(args.ledger, tomllib.loads(args.limits.read_text()))
            else:
                result = programmer_budget.status(args.ledger)
        elif args.command == "execution":
            from . import execution
            if args.action == "prepare":
                result = execution.prepare(Path(args.target), args.workspace)
            else:
                job = execution.directory(args.workspace, args.target)
                if args.action == "preview":
                    result = execution.preview(job)
                elif args.action == "score":
                    result = execution.score_saved(job)
                elif args.action == "report":
                    result = execution.report(job)
                elif args.action == "status":
                    from tool.runner import status
                    result = status(job)
                elif args.action == "proposals":
                    from tool.edit_loop import scheduled_proposals
                    request = execution.read_request(job)
                    if request['selector_schedule'] is None:
                        raise ValueError("Execution has no declared selector schedule")
                    result = {"proposals": scheduled_proposals(request['selector_schedule'], args.parent), "generation_performed": False}
                elif args.action == "compare":
                    if not args.against:
                        raise ValueError("Compare requires --against INCUMBENT_ID")
                    result = execution.compare(job, execution.directory(args.workspace, args.against))
                else:
                    result = execution.action(job, args.action, args.plan_token)
        elif args.command == "start":
            from .intake_cli import run
            result = run(args)
        elif args.command == "import":
            from .imports.legacy_v1 import import_project
            destination = import_project(args.descriptor, args.workspace)
            result = {"project": destination.name, "directory": str(destination), "read_only": True}
        elif args.command == "attach-traces":
            from .inspection import attach_traces
            result = {"trace_ids": attach_traces(args.descriptor, ProjectStore(args.workspace)), "generation_performed": False}
        elif args.command == "attach-evidence":
            from .context import attach_context
            destination = attach_context(args.descriptor, ProjectStore(args.workspace))
            result = {"context": str(destination), "generation_performed": False}
        elif args.command == "describe-probe":
            from .descriptions import attach_description
            result = {"description": str(attach_description(ProjectStore(args.workspace), args.job_id, args.descriptor))}
        elif args.command == "interpret-probe":
            import secrets
            from .probe_jobs import read_probe_job
            from .interpreter import preview, run
            store = ProjectStore(args.workspace)
            job = read_probe_job(store, args.job_id)
            secret = secrets.token_urlsafe(32)
            prepared = preview(store, job, secret)
            result = run(store, job, prepared["plan_token"], secret) if args.run else prepared
        elif args.command == "projects":
            result = {"projects": ProjectStore(args.workspace).list_projects()}
        elif args.command == "show":
            snapshot = ProjectStore(args.workspace).load(args.project_id)
            result = snapshot.measurement if args.measurement else snapshot.project
        elif args.command == "experiment":
            from .experiments import create_experiment
            destination = create_experiment(args.descriptor, args.workspace)
            result = {"experiment_id": destination.name, "directory": str(destination), "generation_performed": False}
        elif args.command == "score":
            from .experiments import TrialStore, score_candidate
            result = score_candidate(TrialStore(args.workspace), args.experiment_id, args.responses.read_bytes())
        elif args.command == "report":
            from .experiments import TrialStore
            from .reports import report
            from . import execution
            paired = execution.directory(args.workspace, args.experiment_id)
            result = execution.report(paired) if paired.exists() else report(TrialStore(args.workspace), args.experiment_id)
        elif args.command == "draft":
            from .drafts import plan_draft, read_draft
            from .identity import read_json
            store = ProjectStore(args.workspace)
            result = (plan_draft(store, args.project_id, read_json(args.request.read_bytes()))
                      if args.action == "preview" else read_draft(store, args.draft_id))
        else:
            from .web_app import serve
            serve(ProjectStore(args.workspace), args.port)
            return
    except (OSError, ValueError, KeyError, PermissionError) as exc:
        parser.exit(2, f"lab: {exc}\n")
    if getattr(args, 'format', 'json') == 'table':
        if not isinstance(result, dict) or 'rows' not in result or args.command not in ('report', 'execution'):
            parser.exit(2, 'lab: table format requires a paired execution report\n')
        from .execution import format_table
        print(format_table(result))
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
