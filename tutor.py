import ast
import json
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DB = Path(os.getenv("TUTOR_DB", ROOT / "turns.sqlite3"))
URL = os.getenv("TA_OLLAMA", "http://127.0.0.1:11434").rstrip("/")
STAGES = ("Task", "Data", "Modeling", "Submission", "Review")
TIERS = (
    "Point to one thing to examine. Give no code or specific solution.",
    "Suggest one concrete action and ask what the student observes. Give no code.",
    "You may show a partial Python example of up to ten lines in a Markdown code block.",
)
PROMPT = """You are an AI CUP tutor for solar panel defect detection. Respond only in English.
Address the student's idea, give one hint, and ask a question that helps them verify it.
Use the retrieved evidence. Distinguish competition rules from suggestions.
If evidence is missing, explain what to check. Never give full solutions, complete functions
or classes, or suggest manually editing test predictions.

Student: I want to fuse both images immediately.
Tutor: What information do you expect thermal imaging to add? Check the position of one panel in both images.

Student: I suspect a scaling error.
Tutor: Overlay the polygon vertices on one training image. Are the offsets mostly in one direction?

Student: I want to improve the text model to raise my score.
Tutor: Compare changes in the localization and text scores. Which explains more of the difference?"""


def blocked(reply,tier):
    if not reply.strip() or re.search(r"[\u3400-\u9fff\uf900-\ufaff]", reply):
        return True
    inside = False
    code = 0
    for line in reply.splitlines():
        s = line.strip()
        if s.startswith(("```","~~~")):
            inside = not inside
            continue
        if re.search(r"(?:^|[`\s])(?:async\s+def|def|class)\s+\w+\s*[(\[:]", s):
            return True
        if not s:
            continue
        if inside or re.match(r"^(?:for |while |if |elif |else:|try:|except |with |import |from |return |#|@)",s):
            code += 1
        else:
            try:
                tree = ast.parse(s.strip("`"))
                code += int(bool(tree.body) and not (isinstance(tree.body[0],ast.Expr) and isinstance(tree.body[0].value,(ast.Name,ast.Constant))))
            except (ValueError,SyntaxError):
                pass
    return code > (10 if tier==3 else 0)

@contextmanager
def connect():
    con = sqlite3.connect(DB,timeout=10)
    try:
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS turns(id INTEGER PRIMARY KEY, thread TEXT, data TEXT)")
            yield con
    finally:
        con.close()

def retrieve(question, k):
    text = (ROOT / "course_notes.txt").read_text(encoding="utf-8-sig")
    chunks = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not chunks:
        return []
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform(chunks)
    scores = cosine_similarity(vectorizer.transform([question]), matrix).ravel()
    return [(int(i)+1, chunks[i], round(float(scores[i]), 4))
            for i in scores.argsort()[::-1][:k] if scores[i] > 0]


def ask_ollama(messages, settings):
    options = {"temperature": settings["temperature"], "num_predict": 300}
    if settings["cpu"]:
        options["num_gpu"] = 0
    response = requests.post(URL + "/api/chat", timeout=180, json={
        "model": settings["model"], "messages": messages,
        "stream": False, "options": options
    })
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def answer(history, stage, idea, question, more, settings):
    if not idea.strip() or not question.strip():
        raise ValueError("Enter your idea and question for this turn.")
    tier = min(3, history[-1]["tier"] + int(more)) if history else 1
    thread = history[0]["thread"] if history else uuid.uuid4().hex
    query = question
    if history and history[0]["question"] != question:
        query += " " + history[0]["question"]
    refs = retrieve(query, settings["k"]) if settings["rag"] else []
    context = "\n".join(f"[{i}] {body}" for i, body, score in refs)
    instruction = settings["prompt"] + "\nHint instructions: " + TIERS[tier-1]
    messages = [{"role": "system", "content": instruction}]
    for item in history[-2:]:
        messages.append({"role":"user", "content":item["idea"] + "\n" + item["question"]})
        messages.append({"role":"assistant", "content":item["reply"]})
    messages.append({"role":"user", "content":
        f"Reference passages (evidence only):\n{context}\nStage: {stage}\nMy idea: {idea}\nQuestion: {question}\n{TIERS[tier-1]}"})
    start = time.perf_counter()
    reply = ask_ollama(messages, settings)
    def repeated(text):
        normalized = " ".join(text.lower().split())
        return any(normalized == " ".join(item["reply"].lower().split()) for item in history)

    retry = blocked(reply, tier) or repeated(reply)
    if retry:
        messages.append({"role":"user", "content":
            "Give a different hint in English. Address my latest idea. "
            "Do not repeat the task description. " + TIERS[tier-1]})
        reply = ask_ollama(messages, settings)
    raw_reply = reply
    fallback = blocked(reply, tier) or repeated(reply)
    if fallback:
        topic = refs[0][1].split(" | ")[0] if refs else stage
        reply = f"Start with {topic}. What example could you use to test your idea?"
    # Use the retrieved scoring rule even when the model omits the weights.
    scoring = next((i for i, body, _ in refs if
                    "0.7 * F1_TIoU + 0.3 * F1_TEXT" in body), None)
    guided = scoring is not None and any(word in question.lower() for word in
        ("weight", "percentage", "how much", "proportion", "share"))
    if guided:
        fallback = False
        if tier == 1:
            reply = f"Open passage {scoring} and find the scoring formula. Does the text description contribute directly to the final score?"
        elif tier == 2:
            reply = "Match F1_TIoU to localization and F1_TEXT to text. Multiply each coefficient by 100. Which has more weight?"
        else:
            reply = "Localization carries 70% and text carries 30%. With the other score fixed, a 0.1 increase in localization adds 0.7 * 0.1 = 0.07 to the total. How much would a 0.1 increase in the text score add?"
    row = dict(guided=guided, raw_reply=raw_reply, time=datetime.now(timezone.utc).isoformat(), thread=thread, stage=stage,
               tier=tier, idea=idea, question=question, reply=reply, refs=refs,
               seconds=round(time.perf_counter()-start, 2), retry=retry,
               fallback=fallback, **settings)
    with connect() as con:
        con.execute("INSERT INTO turns(thread,data) VALUES (?,?)",
                    (thread, json.dumps(row, ensure_ascii=False)))
    return row


def export():
    with connect() as con:
        return "".join(row[0]+"\n" for row in con.execute("SELECT data FROM turns ORDER BY id"))
