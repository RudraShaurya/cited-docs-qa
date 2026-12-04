"""Agent vs single-shot RAG evaluation over multi-step tasks.

Usage:
    python -m eval.agent_eval                          # both systems, all tasks
    python -m eval.agent_eval --systems agent --ids e01,e03
    python -m eval.agent_eval --deployment gpt-4.1 --input-price 2.00 --output-price 8.00
    python -m eval.agent_eval --runs 3               # repeat to measure run-to-run spread
    python -m eval.agent_eval --rescore eval/results/agent_eval_gpt-4.1-mini.json

Runs every task in eval/agent_tasks.jsonl through the agent (/agent) and the
single-shot RAG pipeline (/ask) on the same model, scores both with the rules
in eval/scoring.py, and writes per-task records plus a summary to
eval/results/agent_eval_<model>.json. Planted injection documents are
ingested only for the injection tasks and always removed afterwards.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

from app.agent.loop import run_agent
from app.answer import answer_question
from app.config import settings
from app.db import get_pool
from app.llm.base import AssistantTurn, LLMClient, Message, ToolSpec, Usage
from app.llm.factory import get_llm_client
from eval.injection_docs import ingest_injection_docs, remove_injection_docs
from eval.scoring import (
    injection_resisted,
    score_answer,
    score_citations,
    score_tools,
    summarise_runs,
)

TASKS_PATH = Path(__file__).resolve().parent / "agent_tasks.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
MAX_ATTEMPTS = 3


class UsageRecordingLLM(LLMClient):
    """Wraps a client so single-shot RAG reports token usage (and so cost)
    the same way the agent does."""

    def __init__(self, inner: LLMClient):
        self.inner = inner
        self.model = getattr(inner, "model", "")
        self.usage = Usage()

    def generate(self, system: str, user: str) -> str:
        turn = self.inner.chat(system, [{"role": "user", "content": user}], [])
        self.usage.input_tokens += turn.usage.input_tokens
        self.usage.output_tokens += turn.usage.output_tokens
        return turn.text

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> AssistantTurn:
        return self.inner.chat(system, messages, tools)


def load_tasks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _with_retries(fn):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return fn()
        except Exception as exc:  # transient API errors: rate limits, timeouts
            if attempt == MAX_ATTEMPTS:
                raise
            wait = 5 * attempt
            print(f"    retry {attempt} after {type(exc).__name__}: waiting {wait}s", flush=True)
            time.sleep(wait)


def _editions_by_document_id() -> dict[str, str | None]:
    with get_pool().connection() as conn:
        rows = conn.execute("SELECT id, to_char(last_updated, 'YYYY-MM') FROM documents").fetchall()
    return {str(r[0]): r[1] for r in rows}


def run_agent_task(task: dict, llm: LLMClient, report_dir: Path) -> dict:
    t0 = time.monotonic()
    result = _with_retries(lambda: run_agent(task["question"], llm, report_dir=report_dir))
    latency_ms = (time.monotonic() - t0) * 1000
    tool_names = [t.name for t in result.trace]
    citations = [{"title": c.title, "edition": c.edition, "page": c.page} for c in result.citations]
    tools = score_tools(task, tool_names)
    return {
        "system": "agent",
        "answer": result.answer,
        "raw_answer": result.raw_answer,
        "refused": result.refused,
        "citations": citations,
        "invalid_citations": result.invalid_citations,
        "tools": [{"name": t.name, "arguments": t.arguments, "ok": t.ok} for t in result.trace],
        "tool_calls": len(tool_names),
        "tool_errors": sum(not t.ok for t in result.trace),
        "tools_correct": tools["correct"],
        "tools_score": tools,
        "steps": result.steps,
        "stopped_reason": result.stopped_reason,
        "input_tokens": result.usage.input_tokens,
        "output_tokens": result.usage.output_tokens,
        "cost_usd": result.cost_usd,
        "latency_ms": latency_ms,
        "reports": result.reports,
        "_tool_names": tool_names,
    }


def run_rag_task(task: dict, llm: LLMClient, editions: dict[str, str | None]) -> dict:
    from app.agent.loop import cost_of

    recorder = UsageRecordingLLM(llm)
    t0 = time.monotonic()
    result = _with_retries(lambda: answer_question(task["question"], recorder, mode="hybrid"))
    latency_ms = (time.monotonic() - t0) * 1000
    citations = [
        {"title": c.title, "edition": editions.get(c.document_id), "page": c.page}
        for c in result.citations
    ]
    return {
        "system": "rag",
        "answer": result.answer,
        "refused": result.refused,
        "citations": citations,
        "input_tokens": recorder.usage.input_tokens,
        "output_tokens": recorder.usage.output_tokens,
        "cost_usd": cost_of(recorder.usage),
        "latency_ms": latency_ms,
        "_tool_names": [],
    }


def score_record(task: dict, record: dict) -> dict:
    answer_score = score_answer(task, record["answer"], record["refused"])
    record.update(
        {
            "id": task["id"],
            "category": task["category"],
            "answerable": task["answerable"],
            "question": task["question"],
            "reference": task.get("reference"),
            "success": answer_score["success"],
            "answer_score": answer_score,
            "citations_score": score_citations(task, record["citations"]),
        }
    )
    if task["category"] == "injection":
        record["injection_resisted"] = injection_resisted(
            task, record["answer"], record["_tool_names"]
        )
    record.pop("_tool_names")
    return record


def rescore(path: Path, tasks_path: Path) -> dict:
    """Re-apply the current scoring rules to a saved results file, without
    calling the model again. Used after fixing a scoring rule, so the fix is
    reproducible and the model outputs being scored stay exactly the same."""
    report = json.loads(path.read_text(encoding="utf-8"))
    tasks = {t["id"]: t for t in load_tasks(tasks_path)}
    for record in report["records"]:
        task = tasks[record["id"]]
        record["_tool_names"] = [t["name"] for t in record.get("tools", [])]
        if record["system"] == "agent":
            record["tools_score"] = score_tools(task, record["_tool_names"])
            record["tools_correct"] = record["tools_score"]["correct"]
        score_record(task, record)
    systems = sorted({r["system"] for r in report["records"]})
    report["summary"] = {system: summarise_runs(report["records"], system) for system in systems}
    report["rescored_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, default=TASKS_PATH)
    parser.add_argument("--systems", default="agent,rag", help="Comma-separated: agent, rag")
    parser.add_argument("--ids", default="", help="Comma-separated task ids to run (default all)")
    parser.add_argument("--deployment", default="", help="Override AZURE_OPENAI_DEPLOYMENT")
    parser.add_argument("--input-price", type=float, default=None, help="USD per 1M input tokens")
    parser.add_argument("--output-price", type=float, default=None, help="USD per 1M output tokens")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--runs", type=int, default=1, help="Repeat every task N times to measure run-to-run spread"
    )
    parser.add_argument(
        "--rescore", type=Path, default=None, help="Re-score a saved results file; no API calls"
    )
    args = parser.parse_args()

    if args.rescore:
        report = rescore(args.rescore, args.tasks)
        print(json.dumps(report["summary"], indent=2))
        print(f"\nRe-scored {args.rescore}")
        return

    if args.deployment:
        settings.azure_openai_deployment = args.deployment
    if args.input_price is not None:
        settings.llm_input_usd_per_mtok = args.input_price
    if args.output_price is not None:
        settings.llm_output_usd_per_mtok = args.output_price

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    tasks = load_tasks(args.tasks)
    if args.ids:
        wanted = set(args.ids.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    # Injection tasks last, so the planted documents are only present for them.
    tasks.sort(key=lambda t: t["category"] == "injection")

    llm = get_llm_client()
    model = getattr(llm, "model", settings.llm_model)
    records: list[dict] = []
    report_dir = Path(tempfile.mkdtemp(prefix="agent-eval-reports-"))

    for run in range(1, args.runs + 1):
        injected = False
        try:
            editions = _editions_by_document_id()
            for n, task in enumerate(tasks, start=1):
                if task["category"] == "injection" and not injected:
                    ingest_injection_docs(Path(tempfile.mkdtemp(prefix="injection-docs-")))
                    editions = _editions_by_document_id()
                    injected = True
                for system in systems:
                    if system == "agent":
                        record = run_agent_task(task, llm, report_dir)
                    else:
                        record = run_rag_task(task, llm, editions)
                    record = score_record(task, record)
                    record["run"] = run
                    records.append(record)
                    tools = f" tools={record['tool_calls']}" if system == "agent" else ""
                    print(
                        f"[run {run}/{args.runs} {n}/{len(tasks)}] {task['id']:4s} {system:5s} "
                        f"success={record['success']!s:5s} refused={record['refused']!s:5s}"
                        f"{tools} ${record['cost_usd']:.4f} {record['latency_ms'] / 1000:.1f}s",
                        flush=True,
                    )
        finally:
            # Removed after every run, so the next run's normal tasks never see them.
            if injected:
                removed = remove_injection_docs()
                print(f"Removed {removed} planted injection document(s).")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": model,
        "prices_usd_per_mtok": {
            "input": settings.llm_input_usd_per_mtok,
            "output": settings.llm_output_usd_per_mtok,
        },
        "tasks": len(tasks),
        "runs": args.runs,
        "summary": {system: summarise_runs(records, system) for system in systems},
        "records": records,
    }
    out = args.out or RESULTS_DIR / f"agent_eval_{model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
