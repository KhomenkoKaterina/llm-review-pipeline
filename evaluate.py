
import json
import os
import re

import pandas as pd

from normalize import normalize_label, normalize_skills

LABELS_PATH = "data/labels.csv"
PRED_PATH = "data/extracted.jsonl"
DEV_IDS_PATH = "data/dev_ids.txt"
ERRORS_PATH = "data/eval_errors.csv"


def parse_bool(v):
    s = str(v).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def parse_skills(v) -> list[str]:
    if pd.isna(v):
        return []
    return normalize_skills(re.split(r"[;]", str(v)))


def parse_years(v):
    if pd.isna(v) or str(v).strip().lower() in {"", "null", "none", "nan"}:
        return None
    try:
        return int(float(v))
    except ValueError:
        return None


def load_predictions() -> dict[int, dict]:
    preds = {}
    with open(PRED_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                preds[int(rec["id"])] = rec
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return preds



def prf(true_set: set, pred_set: set) -> tuple[float, float, float]:
    tp = len(true_set & pred_set)
    p = tp / len(pred_set) if pred_set else 0.0
    r = tp / len(true_set) if true_set else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def class_report(name: str, y_true: list, y_pred: list) -> None:
    n = len(y_true)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / n
    majority = max(set(y_true), key=y_true.count)
    baseline = y_true.count(majority) / n
    print(f"\n[{name}]  accuracy = {acc:.2f}   "
          f"базова лінія (завжди '{majority}') = {baseline:.2f}")
    for c in sorted(set(y_true) | set(y_pred), key=str):
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        print(f"   {str(c):<14} P={pr:.2f}  R={rc:.2f}  F1={f1:.2f}  "
              f"(у розмітці: {y_true.count(c)})")


def evaluate(title: str, rows: list[dict], errors: list[dict]) -> None:
    print("\n" + "=" * 60)
    print(f"{title}: {len(rows)} вакансій")
    print("=" * 60)
    if not rows:
        print("Немає даних.")
        return

    for field in ("remote", "education"):
        y_t = [r["label"][field] for r in rows]
        y_p = [r["pred"][field] for r in rows]
        class_report(field, y_t, y_p)
        for r, t, p in zip(rows, y_t, y_p):
            if t != p:
                errors.append({"set": title, "id": r["id"], "field": field,
                               "label": t, "pred": p})

    y_t = [r["label"]["salary_mentioned"] for r in rows]
    y_p = [bool(r["pred"]["salary_mentioned"]) for r in rows]
    class_report("salary_mentioned", y_t, y_p)
    for r, t, p in zip(rows, y_t, y_p):
        if t != p:
            errors.append({"set": title, "id": r["id"],
                           "field": "salary_mentioned", "label": t, "pred": p})

    exact = mae_sum = mae_n = 0
    for r in rows:
        t, p = r["label"]["years_experience_min"], r["pred"]["years_experience_min"]
        if t == p:
            exact += 1
        else:
            errors.append({"set": title, "id": r["id"],
                           "field": "years_experience_min", "label": t, "pred": p})
        if t is not None and p is not None:
            mae_sum += abs(t - p)
            mae_n += 1
    print(f"\n[years_experience_min]  точний збіг = {exact / len(rows):.2f}", end="")
    print(f"   MAE (де є обидва числа) = {mae_sum / mae_n:.2f}" if mae_n else "")

    ps, rs, fs = [], [], []
    tp_all = pred_all = true_all = 0
    for r in rows:
        t = set(r["label"]["skills"])
        p = set(normalize_skills(r["pred"]["skills"]))
        pr, rc, f = prf(t, p)
        ps.append(pr), rs.append(rc), fs.append(f)
        tp_all += len(t & p)
        pred_all += len(p)
        true_all += len(t)
        if t != p:
            errors.append({"set": title, "id": r["id"], "field": "skills",
                           "label": "; ".join(sorted(t - p)) or "-",
                           "pred": "; ".join(sorted(p - t)) or "-"})
    n = len(rows)
    print(f"\n[skills]  середнє по вакансіях: P={sum(ps)/n:.2f}  "
          f"R={sum(rs)/n:.2f}  F1={sum(fs)/n:.2f}")
    micro_p = tp_all / pred_all if pred_all else 0.0
    micro_r = tp_all / true_all if true_all else 0.0
    print(f"          сумарно (micro):    P={micro_p:.2f}  R={micro_r:.2f}")
    print("          (у eval_errors.csv для навичок: label = пропущені моделлю, "
          "pred = зайві)")


def main() -> None:
    labels = pd.read_csv(LABELS_PATH)
    preds = load_predictions()

    rows, missing = [], []
    for _, r in labels.iterrows():
        job_id = int(r["id"])
        if job_id not in preds:
            missing.append(job_id)
            continue
        rows.append({
            "id": job_id,
            "label": {
                "remote": normalize_label(r["remote"]),
                "education": normalize_label(r["education"]),
                "salary_mentioned": bool(parse_bool(r["salary_mentioned"])),
                "years_experience_min": parse_years(r["years_experience_min"]),
                "skills": parse_skills(r["skills"]),
            },
            "pred": preds[job_id],
        })

    print(f"Розмічено: {len(labels)}, є відповіді моделі: {len(rows)}, "
          f"немає відповіді: {len(missing)}")
    if missing:
        print("  Без відповіді (id):", missing[:20], "..." if len(missing) > 20 else "")

    errors: list[dict] = []
    if os.path.exists(DEV_IDS_PATH):
        with open(DEV_IDS_PATH, encoding="utf-8") as f:
            dev_ids = {int(x) for x in f.read().split() if x.strip().isdigit()}
        evaluate("DEV (підбір промпту)", [r for r in rows if r["id"] in dev_ids], errors)
        evaluate("TEST (фінальні метрики)", [r for r in rows if r["id"] not in dev_ids], errors)
    else:
        evaluate("УСІ розмічені", rows, errors)

    if errors:
        pd.DataFrame(errors).to_csv(ERRORS_PATH, index=False, encoding="utf-8-sig")
        print(f"\nРозбіжності ({len(errors)}) збережено в {ERRORS_PATH}")


if __name__ == "__main__":
    main()