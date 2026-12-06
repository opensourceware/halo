"""Build the shared document index and the prompt seeds consumed by Halo."""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

DATASET = "OpenResearcher/OpenResearcher-Corpus-Gold-Doc"
PAGE_CHARS = 1600


def build_corpus(rows, output: Path, count: int):
    """Write inside a new run directory. Publish prompts only after a complete import."""
    output.mkdir()
    prompts = {}
    questions = set()
    with closing(sqlite3.connect(output / "documents.sqlite")) as db, db:
        db.execute("CREATE TABLE docs (id TEXT PRIMARY KEY, url TEXT, body TEXT)")
        for row in rows:
            qid, question, answer = row["query_id"], row["query"].strip(), row["answer"].strip()
            canonical = " ".join(question.casefold().split())
            docs = [d for d in row["gold_docs"] if d["text"] and d["text"].strip()]
            if not question or not answer or not docs or qid in prompts or canonical in questions:
                continue
            for doc in docs:
                body = doc["text"].strip()
                key = hashlib.sha256(body.encode()).hexdigest()[:20]
                db.execute("INSERT OR IGNORE INTO docs VALUES (?, ?, ?)", (key, doc["url"], body))
            prompts[qid] = {"qid": qid, "question": question, "answer": answer}
            questions.add(canonical)
            if len(prompts) == count:
                break
        if count != len(prompts):
            raise ValueError(f"Requested {count} unique questions with evidence, found {len(prompts)}")
        db.execute("CREATE VIRTUAL TABLE hits USING fts5(url, body, content='docs', content_rowid='rowid')")
        db.execute("INSERT INTO hits(hits) VALUES('rebuild')")
    (output / "questions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in prompts.values()))


class Corpus:
    def __init__(self, path):
        self.uri = Path(path).resolve().as_uri() + "?mode=ro"

    def search(self, query: str) -> str:
        words = re.findall(r"\w+", query[:512])[:16]
        if not words:
            return "Enter search terms."
        expr = " OR ".join(f'"{w}"' for w in words)
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            rows = db.execute(
                "SELECT docs.id, docs.url, snippet(hits, 1, '', '', '...', 20) "
                "FROM hits JOIN docs ON docs.rowid=hits.rowid WHERE hits MATCH ? ORDER BY rank, docs.id LIMIT 3",
                (expr,),
            ).fetchall()
        return "\n".join(f"{key} {url[:160]} — {snippet[:260]}" for key, url, snippet in rows) or "No matches."

    def open(self, doc_id: str, offset: int = 0) -> str:
        if type(offset) is not int or offset < 0 or offset > 2**31:
            return "Use a nonnegative integer character offset."
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            row = db.execute(
                "SELECT substr(body, ?, ?) FROM docs WHERE id=?", (offset + 1, PAGE_CHARS, doc_id)
            ).fetchone()
        if row is None:
            return "Unknown document ID."
        return row[0] or "End of document."

    def find(self, doc_id: str, text: str) -> str:
        if not text.strip():
            return "Enter text to find."
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            row = db.execute("SELECT instr(lower(body),lower(?)) FROM docs WHERE id=?", (text, doc_id)).fetchone()
        if row is None or row[0] == 0:
            return "No match."
        start = max(0, row[0] - 121)
        return f"Offset {start}\n{self.open(doc_id, start)}"
