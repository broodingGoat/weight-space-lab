"""Run a paired comparison from a terminal using the same runner as the browser."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .core import read_task
from .server import Lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.local.toml"))
    parser.add_argument("--task", type=Path, default=Path("examples/qwen-coding-regression/task.json"))
    parser.add_argument("--resume", help="Resume a saved job ID using its frozen request")
    parser.add_argument("--detach", action="store_true", help="Start the durable job without waiting")
    args = parser.parse_args()
    lab = Lab(args.config, args.task)
    run_id = lab.resume(args.resume) if args.resume else lab.start(read_task(lab.task_path)["version"])
    print(f"Comparison: {run_id}\nResults: {lab.runs / run_id}", flush=True)
    if args.detach:
        return
    last = None
    try:
        while True:
            row = lab.get_run(run_id)
            progress = row.get("progress", {})
            message = (progress.get("role"), progress.get("message"))
            if message != last and message[1]:
                print(f"[{message[0]}] {message[1]}", flush=True)
                last = message
            if row["status"] != "running":
                break
            time.sleep(1)
    except KeyboardInterrupt:
        lab.cancel(run_id)
        print("Cancelling worker…", flush=True)
        while lab.active:
            time.sleep(0.1)
        raise SystemExit(130)
    for role, result in row["results"].items():
        print(f"\n--- {role}: {result['model_name']} ---\n{result['raw_response']}")
        print(f"{result['output_tokens']} tokens; {result['generation_seconds']}s; {result['termination']}")
    print(f"\nStatus: {row['status']}")
    if row.get("error"):
        print(row["error"])
    raise SystemExit(0 if row["status"] == "complete" else 1)


if __name__ == "__main__":
    main()
