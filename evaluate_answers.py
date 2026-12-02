#!/usr/bin/env python3
"""Run the answer pipeline on a question set and save a reviewable evaluation report.

Live provider calls are opt-in because they may incur API charges:
    python evaluate_answers.py --live --limit 3
    python evaluate_answers.py --live
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from answer_generation import (
    generate_answer,
    load_chunks,
    load_questions,
    retrieve_question_chunks,
)

ROOT = Path(__file__).resolve().parent
PAGE_RE = re.compile(r"\b(?:pdf|printed)?\s*p\.?\s*(\d+)(?:\s*[-–]\s*(\d+))?", re.I)


def normalize(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def page_bounds(chunk, printed):
    start_key, end_key = ("printed_start", "printed_end") if printed else ("pdf_start", "pdf_end")
    try:
        start = int(chunk[start_key])
        end = int(chunk.get(end_key) or start)
    except (KeyError, TypeError, ValueError):
        return None
    return min(start, end), max(start, end)


def citation_matches_chunk(citation, chunk):
    """Return whether a citation names a retrieved chunk and a page within its range."""
    citation_text = str(citation or "")
    page_match = PAGE_RE.search(citation_text)
    if not page_match:
        return False

    cited_start = int(page_match.group(1))
    cited_end = int(page_match.group(2) or cited_start)
    printed = "printed" in citation_text.lower()
    bounds = page_bounds(chunk, printed)
    if not bounds or cited_end < bounds[0] or cited_start > bounds[1]:
        return False

    citation_normalized = normalize(citation_text)
    citation_label = normalize(citation_text.split(",", 1)[0])
    chunk_id = normalize(chunk.get("id"))
    title = normalize(chunk.get("title"))
    doc = normalize(chunk.get("doc"))
    names_document = (
        (chunk_id and chunk_id in citation_normalized)
        or (
            title
            and (
                title in citation_normalized
                or (len(citation_label) >= 8 and title.startswith(citation_label))
            )
        )
        or (doc and re.search(rf"\b{re.escape(doc)}\b", citation_text.lower()) is not None)
    )
    return bool(names_document)


def resolve_citations(citations, chunks):
    results = []
    for citation in citations or []:
        results.append({
            "citation": str(citation),
            "resolved": any(citation_matches_chunk(citation, chunk) for chunk in chunks),
        })
    return results


def run_evaluation(questions, chunks):
    rows = []
    for question in questions:
        selected = retrieve_question_chunks(question, chunks)
        started = time.perf_counter()
        answer = generate_answer(question, selected)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        citation_results = resolve_citations(answer.get("citations"), selected)
        rows.append({
            "id": str(question.get("id", "")),
            "type": question.get("type", ""),
            "trap_kind": question.get("trap_kind", ""),
            "figure_tag": question.get("figure_tag", ""),
            "question": question["question"],
            "provider": answer.get("provider", "unknown"),
            "provider_attempts": answer.get("provider_attempts", []),
            "provider_errors": answer.get("provider_errors", []),
            "latency_ms": latency_ms,
            "unsupported": bool(answer.get("unsupported", False)),
            "answer": answer.get("answer", ""),
            "citation_results": citation_results,
            "human_correctness": "",
            "human_faithfulness": "",
        })
    return rows


def summarize(rows):
    provider_counts = Counter(row["provider"] for row in rows)
    citation_results = [
        citation
        for row in rows
        for citation in row["citation_results"]
    ]
    resolved_count = sum(item["resolved"] for item in citation_results)
    return {
        "question_count": len(rows),
        "providers": dict(sorted(provider_counts.items())),
        "mean_latency_ms": round(
            sum(row["latency_ms"] for row in rows) / len(rows), 1
        ) if rows else 0,
        "citation_count": len(citation_results),
        "citations_matching_retrieved_source_and_page": resolved_count,
        "citation_match_rate": round(resolved_count / len(citation_results), 4)
        if citation_results else None,
        "correctness_and_faithfulness": "require human review; not automatically scored",
    }


def write_report(rows, output_prefix):
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_prefix.with_suffix(".csv")
    json_path = output_prefix.with_suffix(".json")
    fields = [
        "id", "type", "trap_kind", "figure_tag", "question", "provider",
        "provider_attempts", "provider_errors", "latency_ms", "unsupported",
        "answer", "citation_results", "human_correctness", "human_faithfulness",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **row,
                "provider_attempts": json.dumps(row["provider_attempts"]),
                "provider_errors": json.dumps(row["provider_errors"]),
                "citation_results": json.dumps(row["citation_results"], ensure_ascii=False),
            })

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": summarize(rows),
        "results": rows,
    }
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, json_path, report["summary"]


def load_env_file(path):
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, value = line.partition("=")
            key = key.strip()
            if not separator or key not in {"GEMINI_API_KEY", "GROQ_API_KEY"}:
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            os.environ.setdefault(key, value)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate answers with explicit live-call consent.")
    parser.add_argument("--eval", default="evaluation_set.csv", help="CSV with id, type, and question columns")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N questions")
    parser.add_argument("--out-prefix", help="output path prefix; defaults to a timestamped file in results/")
    parser.add_argument("--env-file", help="optional local file from which to load provider keys")
    parser.add_argument("--live", action="store_true", help="allow live Gemini/Groq calls, which may incur charges")
    args = parser.parse_args(argv)

    if not args.live:
        parser.error("live provider calls are disabled by default; pass --live to proceed")
    if args.env_file:
        env_path = Path(args.env_file)
        if not env_path.is_absolute():
            env_path = ROOT / env_path
        if not env_path.is_file():
            parser.error(f"environment file not found: {env_path}")
        load_env_file(env_path)
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GROQ_API_KEY")):
        parser.error("set GEMINI_API_KEY and/or GROQ_API_KEY in the local environment first")
    if args.limit < 0:
        parser.error("--limit cannot be negative")

    eval_path = Path(args.eval)
    if not eval_path.is_absolute():
        eval_path = ROOT / eval_path
    questions = load_questions(eval_path)
    if args.limit:
        questions = questions[:args.limit]
    if not questions:
        parser.error(f"no evaluation questions found in {eval_path}")
    if any(not question.get("question") for question in questions):
        parser.error("each evaluation row must contain a non-empty question")

    chunks = load_chunks()
    if not chunks:
        parser.error(f"no chunks found under {ROOT / 'chunks'}")
    rows = run_evaluation(questions, chunks)

    if args.out_prefix:
        output_prefix = Path(args.out_prefix)
        if not output_prefix.is_absolute():
            output_prefix = ROOT / output_prefix
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_prefix = ROOT / "results" / f"live_eval_{timestamp}"
    csv_path, json_path, summary = write_report(rows, output_prefix)
    print(json.dumps(summary, indent=2))
    print(f"CSV report: {csv_path}")
    print(f"JSON report: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
