import json
import os
import sys
import time
from datetime import datetime
 
import pandas as pd
 
from llm_client import ask_structured
from schemas import JobFeatures
 
INPUT_PATH = "data/sample.csv"
OUTPUT_PATH = "data/extracted.jsonl"
ERRORS_PATH = "data/errors.log"  
PAUSE_SECONDS = 5    
SYSTEM = """You extract structured data from job postings.
Return a JSON object with exactly these fields:
 
- remote: one of "remote", "hybrid", "onsite", "not_specified".
  Use "not_specified" if the text does not say where the work is done.
- skills: list of technical skills that are explicitly named in the text:
  programming languages, libraries, tools, platforms, databases, and named
  technical methods or techniques. Go through the requirements,
  qualifications and preferred / nice-to-have sections one item at a time
  and extract each named item, using the wording from the text.
  IMPORTANT: fields of study listed in degree or education requirements
  (e.g. "degree in Statistics, Mathematics or Computer Science") are NOT
  skills. List a subject as a skill only if the text asks for experience,
  knowledge or skills in it (e.g. "experience with statistical modeling").
  Do NOT add a term that does not appear in the text, even if it is implied.
  Do NOT include soft skills, management or leadership skills, business
  domains, or generic phrases. Use short names (1-3 words), no versions.
- years_experience_min: the minimum number of years of experience as an integer,
  or null if the text does not state it. If a range is given (e.g. "3-5 years"),
  use the lower number.
- education: the minimum education level required, one of "bachelor", "master",
  "phd", "not_specified". Use "not_specified" if no degree is mentioned.
- salary_mentioned: true only if a concrete salary amount or range is given.
  Phrases like "competitive salary" do not count.
 
Rules:
- Use ONLY information that is present in the text.
- If something is not stated, use "not_specified" or null. Never guess.
- Use exactly the allowed values listed above, in lowercase.
"""
 
def load_done_ids() -> set[int]:
    done = set()
    if not os.path.exists(OUTPUT_PATH):
        return done
    with open(OUTPUT_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(int(json.loads(line)["id"]))
            except (json.JSONDecodeError, KeyError, ValueError):
                continue  
    return done
 
 
def append_jsonl(path: str, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
 
 
def log_error(job_id: int, error: Exception) -> None:
    stamp = datetime.now().isoformat(timespec="seconds")
    with open(ERRORS_PATH, "a", encoding="utf-8") as f:
        f.write(f"{stamp}\tid={job_id}\t{type(error).__name__}: {error}\n")
 
 
def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
 
    df = pd.read_csv(INPUT_PATH)
    if limit is not None:
        df = df.head(limit)
 
    done_ids = load_done_ids()
    todo = df[~df["id"].isin(done_ids)]
    print(f"Усього: {len(df)}, уже оброблено: {len(df) - len(todo)}, "
          f"лишилось: {len(todo)}")
 
    ok = failed = 0
    started = time.time()
 
    for i, (_, row) in enumerate(todo.iterrows(), start=1):
        job_id = int(row["id"])
        text = str(row["job_description"])
        try:
            result = ask_structured(SYSTEM, text, JobFeatures)
            append_jsonl(OUTPUT_PATH, {"id": job_id, **result.model_dump()})
            ok += 1
        except Exception as e: 
            log_error(job_id, e)
            failed += 1
        print(f"[{i}/{len(todo)}] id={job_id}  ok={ok}  помилок={failed}")
        time.sleep(PAUSE_SECONDS)
 
    minutes = (time.time() - started) / 60
    print(f"\nГотово: {ok} успішно, {failed} з помилками, {minutes:.1f} хв.")
    if failed:
        print(f"Деталі помилок: {ERRORS_PATH}")
 
 
if __name__ == "__main__":
    main()
 