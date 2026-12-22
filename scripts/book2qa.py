#!/usr/bin/env python3
"""Extract text, generate QA pairs with Synthetic Data Kit and export training JSONL.

Run preprocessing on CPU and generation on an allocated GPU node with vLLM.
Each chunk has an independent output directory, safe for Slurm job arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", text)).strip()


def load_book(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".epub":
        from ebooklib import epub, ITEM_DOCUMENT
        from bs4 import BeautifulSoup
        book = epub.read_epub(str(path))
        # The spine defines reading order; ignore navigation entries.
        return "\n\n".join(
            BeautifulSoup(item.get_content(), "html.parser").get_text("\n")
            for item_id, _ in book.spine
            if (item := book.get_item_with_id(item_id)) is not None
            and item.get_type() == ITEM_DOCUMENT
        )
    raise ValueError(f"Unsupported source type: {suffix}")


def approx_tokens(text: str) -> int:
    return (len(text) + 3) // 4


def split_into_chunks(text: str, chunk_tokens: int, overlap_tokens: int) -> list[str]:
    """Use a bounded character window (4 characters/token heuristic), preferring word boundaries."""
    if chunk_tokens < 1 or not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("Require chunk_tokens > overlap_tokens >= 0")
    text = normalize_text(text)
    if not text:
        raise ValueError("No extractable text. Scanned PDFs require OCR.")
    width, overlap = 4 * chunk_tokens, 4 * overlap_tokens
    chunks, start = [], 0
    while start < len(text):
        end = min(start + width, len(text))
        if end < len(text):
            boundary = max(text.rfind(" ", start + width // 2, end),
                           text.rfind("\n", start + width // 2, end))
            if boundary > start + overlap:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def preprocess(book: Path, workdir: Path, chunk_tokens: int = 1200,
               overlap_tokens: int = 150) -> list[Path]:
    workdir = workdir.resolve()
    if workdir.exists() and any(workdir.iterdir()):
        raise ValueError("Preprocessing requires a new or empty work directory.")
    clean = normalize_text(load_book(book))
    chunks = split_into_chunks(clean, chunk_tokens, overlap_tokens)
    chunkdir = workdir / "chunks"
    chunkdir.mkdir(parents=True, exist_ok=True)
    files = []
    for i, chunk in enumerate(chunks):
        path = chunkdir / f"chunk_{i:05d}.txt"
        path.write_text(chunk, encoding="utf-8")
        files.append(path)
    (workdir / "clean.txt").write_text(clean, encoding="utf-8")
    write_json(workdir / "manifest.json", {
        "source": book.name, "source_sha256": hashlib.sha256(book.read_bytes()).hexdigest(),
        "chunk_tokens_estimate": chunk_tokens, "overlap_tokens_estimate": overlap_tokens,
        "chunks": [path.name for path in files],
    })
    return files


def chunks_from_manifest(workdir: Path) -> list[Path]:
    obj = json.loads((workdir / "manifest.json").read_text(encoding="utf-8"))
    names = obj["chunks"]
    if names != [f"chunk_{i:05d}.txt" for i in range(len(names))] or not names:
        raise ValueError("Invalid or empty chunk manifest")
    files = [workdir / "chunks" / name for name in names]
    if not all(path.is_file() for path in files):
        raise FileNotFoundError("Missing manifest chunk")
    return files


def read_pairs(path: Path, *, curated: bool = False) -> list[dict]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        key = "filtered_pairs" if curated else "qa_pairs"
        obj = obj.get(key)
    if not isinstance(obj, list):
        raise ValueError(f"Expected QA list: {path}")
    pairs = []
    for pair in obj:
        if not isinstance(pair, dict):
            raise ValueError(f"Malformed QA item: {path}")
        q, a = pair.get("question"), pair.get("answer")
        if not isinstance(q, str) or not q.strip() or not isinstance(a, str) or not a.strip():
            continue
        pairs.append({"question": q.strip(), "answer": a.strip()})
    return pairs


def wait_for_model(url: str, model: str, seconds: int, proc=None) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError("vLLM exited; see server log.")
        try:
            with urlopen(url.rstrip("/") + "/models", timeout=3) as response:
                ids = {row["id"] for row in json.load(response)["data"]}
            if model in ids:
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(2)
    raise TimeoutError(f"Model {model!r} not ready at {url}")


def generate_chunk(chunk: Path, workdir: Path, args: argparse.Namespace) -> int:
    import yaml
    # Only one job may work on a chunk. A failed job leaves no completed result.
    root = workdir / "generated"
    root.mkdir(exist_ok=True)
    dest = root / chunk.stem
    lock = root / (chunk.stem + ".lock")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Chunk locked: {chunk.stem}; check that its job is stopped.") from exc
    try:
        if dest.exists():
            raise FileExistsError(f"Completed chunk already exists: {dest}")
        with tempfile.TemporaryDirectory(prefix=chunk.stem + "-", dir=root) as temp:
            stage = Path(temp)
            cfg = stage / "sdk.yaml"
            cfg.write_text(yaml.safe_dump({
                "llm": {"provider": "vllm"},
                "vllm": {"api_base": args.base_url, "model": args.model},
                "generation": {"temperature": args.temperature,
                               "max_tokens": args.max_tokens, "num_pairs": args.pairs_per_chunk},
            }), encoding="utf-8")
            command = ["synthetic-data-kit", "-c", str(cfg)]
            raw_dir = stage / "raw"
            raw_dir.mkdir()
            # Text is already extracted and cleaned, so SDK ingest is not needed.
            subprocess.run(command + ["create", str(chunk), "--type", "qa",
                                      "-n", str(args.pairs_per_chunk), "-o", str(raw_dir)], check=True)
            files = sorted(raw_dir.glob("*.json"))
            if len(files) != 1:
                raise RuntimeError(f"Expected one SDK QA JSON file, found {len(files)}")
            raw = files[0]
            source = raw
            if args.curate_threshold is not None:
                source = stage / "curated.json"
                subprocess.run(command + ["curate", str(raw), "-t",
                                          str(args.curate_threshold), "-o", str(source)], check=True)
            pairs = read_pairs(source, curated=args.curate_threshold is not None)
            write_json(stage / "pairs.json", {"chunk": chunk.name, "pairs": pairs,
                                              "curated": args.curate_threshold is not None})
            # Preserve raw and curated artifacts, but never silently fall back when curation rejects all.
            stage.rename(dest)
        return len(pairs)
    finally:
        lock.rmdir()


def generate(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir).resolve()
    chunks = chunks_from_manifest(workdir)
    if args.chunk_index is not None:
        if not 0 <= args.chunk_index < len(chunks):
            raise ValueError("Chunk index out of range")
        chunks = [chunks[args.chunk_index]]
    if args.pairs_per_chunk < 1 or args.max_tokens < 1 or args.temperature < 0:
        raise ValueError("Invalid generation parameters")
    if args.curate_threshold is not None and not 1 <= args.curate_threshold <= 10:
        raise ValueError("Curation threshold must be between 1 and 10")
    proc = None
    if args.start_vllm:
        args.base_url = f"http://127.0.0.1:{args.port}/v1"
        log = workdir / f"vllm-{os.getpid()}.log"
        with log.open("w", encoding="utf-8") as stream:
            proc = subprocess.Popen(["vllm", "serve", args.model, "--host", "127.0.0.1",
                                     "--port", str(args.port), "--max-model-len",
                                     str(args.max_model_len)], stdout=stream, stderr=subprocess.STDOUT)
    try:
        wait_for_model(args.base_url, args.model, args.timeout, proc)
        for chunk in chunks:
            print(f"{chunk.name}: {generate_chunk(chunk, workdir, args)} retained pairs", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def export_pairs(workdir: Path, output: Path, *, allow_partial: bool = False,
                 export_format: str = "qa") -> int:
    if export_format not in {"qa", "alpaca", "chatml"}:
        raise ValueError(f"Unsupported export format: {export_format}")
    records = []
    seen = set()
    for chunk in chunks_from_manifest(workdir):
        path = workdir / "generated" / chunk.stem / "pairs.json"
        if not path.exists():
            if allow_partial:
                continue
            raise FileNotFoundError(f"Missing generated result for {chunk.name}")
        result = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(result, dict) or not isinstance(result.get("pairs"), list):
            raise ValueError(f"Malformed chunk result: {path}")
        if "chunk" in result and result["chunk"] != chunk.name:
            raise ValueError(f"Chunk identity mismatch: {path}")
        for pair in result["pairs"]:
            if not isinstance(pair, dict):
                raise ValueError(f"Malformed pair: {path}")
            q, a = pair.get("question"), pair.get("answer")
            if not all(isinstance(value, str) and value.strip() for value in (q, a)):
                raise ValueError(f"Missing or empty QA field: {path}")
            q, a = q.strip(), a.strip()
            key = " ".join(q.casefold().split())
            if key in seen:
                continue
            seen.add(key)
            if export_format == "alpaca":
                record = {"instruction": q, "input": "", "output": a}
            elif export_format == "chatml":
                record = {"messages": [{"role": "user", "content": q},
                                       {"role": "assistant", "content": a}]}
            else:
                record = {"question": q, "answer": a}
            records.append({**record, "source_chunk": chunk.name})
    if not records:
        raise ValueError("No retained QA pairs; inspect generation/curation results.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        for row in records:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(records)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preprocess", "generate", "export", "all"):
        p = sub.add_parser(name)
        p.add_argument("--workdir", type=Path, required=True)
        if name in {"preprocess", "all"}:
            p.add_argument("--book", type=Path, required=True)
            p.add_argument("--chunk-tokens", type=int, default=1200)
            p.add_argument("--overlap-tokens", type=int, default=150)
        if name in {"generate", "all"}:
            p.add_argument("--model", default=os.getenv("VLLM_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct"))
            p.add_argument("--base-url", default=os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
            p.add_argument("--start-vllm", action="store_true")
            p.add_argument("--port", type=int, default=8000)
            p.add_argument("--timeout", type=int, default=300)
            p.add_argument("--max-model-len", type=int, default=8192)
            p.add_argument("--pairs-per-chunk", type=int, default=5)
            p.add_argument("--temperature", type=float, default=0.2)
            p.add_argument("--max-tokens", type=int, default=2048)
            p.add_argument("--curate-threshold", type=float)
            p.add_argument("--chunk-index", type=int)
        if name in {"export", "all"}:
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--format", choices=["qa", "alpaca", "chatml"], default="qa")
            p.add_argument("--allow-partial", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command in {"preprocess", "all"}:
        print(f"Prepared {len(preprocess(args.book, args.workdir, args.chunk_tokens, args.overlap_tokens))} chunks.")
    if args.command in {"generate", "all"}:
        generate(args)
    if args.command in {"export", "all"}:
        print(f"Exported {export_pairs(args.workdir, args.output, allow_partial=args.allow_partial, export_format=args.format)} QA pairs.")


if __name__ == "__main__":
    main()
