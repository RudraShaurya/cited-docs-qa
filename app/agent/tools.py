"""The agent's tools.

Every passage the agent sees (a search hit or a full page) is registered as a
numbered source, [S1], [S2], ... Citations and compare_sections refer to those
markers, so the agent can only cite or compare text it actually retrieved.
Each tool returns a JSON-serialisable dict; a ToolError becomes {"error": ...}
so the model can correct itself instead of the run crashing.
"""

import difflib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from app.agent.calc import CalcError, evaluate
from app.answer import cited_markers
from app.db import get_pool
from app.ingest.chunk import SENTENCE_SPLIT_RE
from app.llm.base import ToolSpec
from app.retrieval.hybrid import retrieve

MAX_SEARCH_K = 10
MAX_DIFF_ITEMS = 20
MAX_REPORT_CHARS = 20_000
MAX_REPORTS_PER_RUN = 3
# Figures worth flagging when they differ between two passages: money,
# percentages and durations, e.g. "$26.44", "25%", "12 weeks", "38 hours".
FIGURE_RE = re.compile(
    r"\$\s?\d[\d,]*(?:\.\d+)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s?%"
    r"|\b\d[\d,]*(?:\.\d+)?\s(?:hours?|days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)


class ToolError(Exception):
    pass


@dataclass
class Source:
    marker: int
    document_id: str
    title: str
    edition: date | None
    is_current: bool
    page: int | None
    text: str
    kind: str  # "chunk" or "page"

    def label(self) -> str:
        edition = self.edition.strftime("%B %Y") if self.edition else "undated"
        status = "current" if self.is_current else "superseded"
        page = f", page {self.page}" if self.page else ""
        return f"{self.title} ({edition} edition, {status}){page}"


@dataclass
class ToolContext:
    sources: dict[int, Source] = field(default_factory=dict)
    report_dir: Path = Path("reports")
    reports_written: list[Path] = field(default_factory=list)

    def add_source(self, **fields) -> Source:
        # The same passage retrieved twice keeps its first marker.
        for existing in self.sources.values():
            if (existing.document_id, existing.page, existing.text) == (
                fields["document_id"],
                fields["page"],
                fields["text"],
            ):
                return existing
        source = Source(marker=len(self.sources) + 1, **fields)
        self.sources[source.marker] = source
        return source

    def get_source(self, ref) -> Source:
        match = re.fullmatch(r"\[?S?(\d+)\]?", str(ref).strip(), re.IGNORECASE)
        if not match or int(match.group(1)) not in self.sources:
            known = ", ".join(f"S{m}" for m in self.sources) or "none yet"
            raise ToolError(f"Unknown source {ref!r}. Known sources: {known}")
        return self.sources[int(match.group(1))]


def _edition_str(d: date | None) -> str | None:
    return d.strftime("%Y-%m") if d else None


def _source_payload(source: Source) -> dict:
    return {
        "source": f"S{source.marker}",
        "document": source.title,
        "edition": _edition_str(source.edition),
        "current": source.is_current,
        "page": source.page,
        "text": source.text,
    }


def _require_str(args: dict, key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"'{key}' is required and must be a non-empty string")
    return value.strip()


# --- search_documents -------------------------------------------------------


def search_documents(args: dict, ctx: ToolContext) -> dict:
    query = _require_str(args, "query")
    include_history = bool(args.get("include_history", False))
    k = args.get("k", 5)
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_SEARCH_K:
        raise ToolError(f"'k' must be an integer from 1 to {MAX_SEARCH_K}")

    chunks = retrieve(query, k=k, mode="hybrid", include_history=include_history)
    results = []
    for chunk in chunks:
        source = ctx.add_source(
            document_id=str(chunk["document_id"]),
            title=chunk["title"],
            edition=chunk.get("last_updated"),
            is_current=chunk.get("is_current", True),
            page=chunk.get("page"),
            text=chunk["text"],
            kind="chunk",
        )
        results.append(_source_payload(source))
    return {"query": query, "include_history": include_history, "results": results}


# --- get_page ---------------------------------------------------------------


def get_page(args: dict, ctx: ToolContext) -> dict:
    document = _require_str(args, "document")
    page = args.get("page")
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        raise ToolError("'page' must be a positive integer")
    edition = args.get("edition")
    if edition is not None and not re.fullmatch(r"\d{4}-\d{2}", str(edition)):
        raise ToolError("'edition' must look like '2023-07' (omit it for the current edition)")

    # Models often pass a source id ("S1") instead of the document name; resolve
    # it to that source's document and, unless given, its edition.
    if re.fullmatch(r"\[?S\d+\]?", document, re.IGNORECASE):
        source = ctx.get_source(document)
        document = source.title
        if edition is None and source.edition is not None:
            edition = _edition_str(source.edition)

    with get_pool().connection() as conn:
        editions = conn.execute(
            """
            SELECT id, title, last_updated, is_current,
                   (SELECT max(page) FROM pages p WHERE p.document_id = d.id)
            FROM documents d
            WHERE lower(family) = lower(%s)
            ORDER BY last_updated DESC NULLS LAST
            """,
            (document,),
        ).fetchall()
        if not editions:
            raise ToolError(
                f"No document named {document!r}. Use the 'document' value from a search result."
            )

        if edition is None:
            chosen = next((e for e in editions if e[3]), editions[0])
        else:
            chosen = next((e for e in editions if _edition_str(e[2]) == edition), None)
            if chosen is None:
                available = ", ".join(_edition_str(e[2]) or "undated" for e in editions)
                raise ToolError(f"No {edition} edition of {document!r}. Available: {available}")

        doc_id, title, last_updated, is_current, max_page = chosen
        row = conn.execute(
            "SELECT text FROM pages WHERE document_id = %s AND page = %s", (doc_id, page)
        ).fetchone()

    if row is None:
        if max_page is None:
            raise ToolError(f"{title!r} has no page-level text (e.g. a DOCX file)")
        raise ToolError(f"{title!r} has pages 1 to {max_page}; page {page} does not exist")

    source = ctx.add_source(
        document_id=str(doc_id),
        title=title,
        edition=last_updated,
        is_current=is_current,
        page=page,
        text=row[0],
        kind="page",
    )
    return _source_payload(source)


# --- compare_sections -------------------------------------------------------


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.replace("’", "'")).strip()
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]


def _figures(text: str) -> list[str]:
    seen: dict[str, None] = {}
    for match in FIGURE_RE.findall(text.replace("’", "'")):
        seen.setdefault(re.sub(r"\s+", " ", match.strip().lower()), None)
    return list(seen)


def compare_sections(args: dict, ctx: ToolContext) -> dict:
    a = ctx.get_source(args.get("source_a"))
    b = ctx.get_source(args.get("source_b"))
    if a.marker == b.marker:
        raise ToolError("source_a and source_b are the same source")

    sentences_a, sentences_b = _sentences(a.text), _sentences(b.text)
    removed: list[str] = []
    added: list[str] = []
    changed: list[dict] = []

    matcher = difflib.SequenceMatcher(a=sentences_a, b=sentences_b, autojunk=False)
    for op, a1, a2, b1, b2 in matcher.get_opcodes():
        if op == "equal":
            continue
        old, new = sentences_a[a1:a2], sentences_b[b1:b2]
        # Pair up replaced sentences that are clearly edits of each other.
        while old and new and difflib.SequenceMatcher(a=old[0], b=new[0]).ratio() >= 0.6:
            changed.append({"before": old.pop(0), "after": new.pop(0)})
        removed.extend(old)
        added.extend(new)

    figures_a, figures_b = _figures(a.text), _figures(b.text)
    return {
        "source_a": f"S{a.marker}: {a.label()}",
        "source_b": f"S{b.marker}: {b.label()}",
        "identical": not (removed or added or changed),
        "changed": changed[:MAX_DIFF_ITEMS],
        "only_in_a": removed[:MAX_DIFF_ITEMS],
        "only_in_b": added[:MAX_DIFF_ITEMS],
        "figures_only_in_a": [f for f in figures_a if f not in figures_b],
        "figures_only_in_b": [f for f in figures_b if f not in figures_a],
        "truncated": max(len(changed), len(removed), len(added)) > MAX_DIFF_ITEMS,
    }


# --- calculate --------------------------------------------------------------


def calculate(args: dict, ctx: ToolContext) -> dict:
    expression = _require_str(args, "expression")
    try:
        return {"expression": expression, "result": evaluate(expression)}
    except CalcError as exc:
        raise ToolError(str(exc)) from exc


# --- create_summary_report --------------------------------------------------


def _slug(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60].strip("-")
    return slug or "report"


def create_summary_report(args: dict, ctx: ToolContext) -> dict:
    title = _require_str(args, "title")
    body = _require_str(args, "body_markdown")
    if len(body) > MAX_REPORT_CHARS:
        raise ToolError(f"Report body too long (max {MAX_REPORT_CHARS} characters)")
    if len(ctx.reports_written) >= MAX_REPORTS_PER_RUN:
        raise ToolError(f"At most {MAX_REPORTS_PER_RUN} reports can be written per request")

    cited = cited_markers(body)
    unknown = [m for m in cited if m not in ctx.sources]
    if unknown:
        raise ToolError(f"Report cites unknown sources: {', '.join(f'S{m}' for m in unknown)}")
    if not cited:
        raise ToolError("A report must cite at least one source, e.g. [S1]")

    sources_section = "\n".join(f"- [S{m}] {ctx.sources[m].label()}" for m in cited)
    content = f"# {title.lstrip('# ')}\n\n{body}\n\n## Sources\n\n{sources_section}\n"

    report_dir = ctx.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = (report_dir / f"{stamp}-{_slug(title)}.md").resolve()
    # The filename is built from a slug, so this can't fail today; it guards
    # against a future change letting the model influence the path.
    if path.parent != report_dir:
        raise ToolError("Refusing to write outside the report directory")
    n = 1
    while path.exists():
        n += 1
        path = report_dir / f"{stamp}-{_slug(title)}-{n}.md"
    path.write_text(content, encoding="utf-8")
    ctx.reports_written.append(path)

    return {"report": path.name, "cited_sources": [f"S{m}" for m in cited]}


# --- registry ---------------------------------------------------------------


@dataclass
class Tool:
    spec: ToolSpec
    run: Callable[[dict, ToolContext], dict]


TOOLS: dict[str, Tool] = {
    t.spec.name: t
    for t in [
        Tool(
            ToolSpec(
                name="search_documents",
                description=(
                    "Hybrid (semantic + keyword) search over the document collection. Returns "
                    "passages, each with a source id like S3 to cite as [S3]. Searches only the "
                    "current edition of each document unless include_history is true; set it "
                    "when the question is about older editions or what changed over time."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "What to search for."},
                        "include_history": {
                            "type": "boolean",
                            "description": "Also search superseded editions. Default false.",
                        },
                        "k": {
                            "type": "integer",
                            "description": f"Number of passages, 1 to {MAX_SEARCH_K}. Default 5.",
                        },
                    },
                    "required": ["query"],
                },
            ),
            search_documents,
        ),
        Tool(
            ToolSpec(
                name="get_page",
                description=(
                    "Fetch the full text of one page of a document, e.g. to read the context "
                    "around a search result. Returns a new source id to cite."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "document": {
                            "type": "string",
                            "description": (
                                "The 'document' value from a search result, or a source id "
                                "like S2 to read the page around that source."
                            ),
                        },
                        "page": {"type": "integer", "description": "Page number, from 1."},
                        "edition": {
                            "type": "string",
                            "description": "Edition as YYYY-MM. Omit for the current edition.",
                        },
                    },
                    "required": ["document", "page"],
                },
            ),
            get_page,
        ),
        Tool(
            ToolSpec(
                name="compare_sections",
                description=(
                    "Structured comparison of two passages you have already retrieved: "
                    "sentences changed, sentences only in one, and figures (money, "
                    "percentages, durations) that differ. Use it to compare editions."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "source_a": {"type": "string", "description": "e.g. S2 (the older one)"},
                        "source_b": {"type": "string", "description": "e.g. S5 (the newer one)"},
                    },
                    "required": ["source_a", "source_b"],
                },
            ),
            compare_sections,
        ),
        Tool(
            ToolSpec(
                name="calculate",
                description=(
                    "Exact arithmetic and date maths; use it instead of doing maths yourself. "
                    "Operators: + - * / // % ** and parentheses. Functions: "
                    "percent_change(old, new), round(x, digits), min, max, abs, "
                    "days_between('2024-07-01', '2026-07-01'), add_days(d, n), "
                    "add_weeks(d, n), add_months(d, n), date('2024-07-01'). "
                    "Dates are ISO strings; date results come back as ISO strings."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "e.g. percent_change(23.23, 26.44) or 38 * 26.44",
                        }
                    },
                    "required": ["expression"],
                },
            ),
            calculate,
        ),
        Tool(
            ToolSpec(
                name="create_summary_report",
                description=(
                    "Save a Markdown report of your findings for the user. Only when the user "
                    "asks for a report or summary document. Every claim must cite a source "
                    "like [S1]; a Sources list is appended automatically."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "body_markdown": {
                            "type": "string",
                            "description": "Report body in Markdown, with [S#] citations.",
                        },
                    },
                    "required": ["title", "body_markdown"],
                },
            ),
            create_summary_report,
        ),
    ]
}


def run_tool(name: str, arguments: dict | None, ctx: ToolContext) -> dict:
    """Run one tool call. Never raises for model mistakes: returns {"error": ...}."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"Unknown tool {name!r}. Available: {sorted(TOOLS)}"}
    if arguments is None:
        return {"error": "Tool arguments were not valid JSON"}
    try:
        return tool.run(arguments, ctx)
    except ToolError as exc:
        return {"error": str(exc)}


def to_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, default=str)
