"""Score one A-EQA run with the OpenEQA judge and 3D-Mem trajectory lengths.

Use --reference with a checkout of https://github.com/yyuncong/3D-Mem-AEQA-Eval.
Unanswered episodes score zero. Questions outside the run are excluded.
"""

import argparse
import json
import math
import os
from pathlib import Path
import pickle
import re
from statistics import mean


DEFAULT_JUDGE = "gpt-4-1106-preview"


def read_json(path):
    return json.loads(path.read_text())


def load_run(run):
    """Prefer the logger's current splits over a possibly older aggregate."""
    files = sorted(run.glob("gpt_answer_*.json")) or [run / "gpt_answer.json"]
    predictions = {}
    lengths = {}
    failures = set()
    for path in files:
        suffix = path.stem[len("gpt_answer"):]
        distances = pickle.loads((run / f"path_length_list{suffix}.pkl").read_bytes())
        for row in read_json(path):
            qid = row["question_id"]
            if qid in predictions:
                raise ValueError(f"Duplicate question in run: {qid}")
            answer = (row["answer"] or "").strip()
            if not answer:
                failures.add(qid)
                continue
            if qid not in distances:
                raise ValueError(f"Missing walked distance for {qid}")
            distance = float(distances[qid])
            if distance < 0 or not math.isfinite(distance):
                raise ValueError(f"Invalid walked distance for {qid}")
            predictions[qid] = answer
            lengths[qid] = distance
    for path in run.glob("fail_list*.pkl"):
        failures.update(pickle.loads(path.read_bytes()))
    overlap = failures.intersection(predictions)
    if overlap:
        raise ValueError(f"Conflicting success and failure records: {sorted(overlap)}")
    if not failures and not predictions:
        raise ValueError("No evaluated episodes in run")
    return predictions, lengths, failures


def build_prompt(reference, item, prediction):
    extra = item.get("extra_answers")
    template = "mmbench.txt" if extra is None else "mmbench-extra.txt"
    prompt = (reference / "prompts" / template).read_text().strip()
    # OpenEQA drops trailing fragments after the last complete sentence.
    end = prediction.rfind(".")
    return prompt.format(
        question=item["question"],
        answer=item["answer"],
        prediction=prediction[:end + 1] if end >= 0 else prediction,
        extra_answers=extra,
    )


def parse_mark(text):
    match = re.fullmatch(r"([1-5])", text.strip()) or re.search(
        r"Your mark:\s*([1-5])\s*(?:\n|$)", text
    )
    if not match:
        raise ValueError(f"Invalid judge response: {text!r}")
    return int(match.group(1))


def make_client():
    from src.const import END_POINT, OPENAI_KEY

    key = os.environ.get("OPENAI_API_KEY") or OPENAI_KEY
    if not key or key == "Your API Key":
        raise ValueError("Set OPENAI_API_KEY or configure OPENAI_KEY in src/const.py")
    endpoint = os.environ.get("OPENAI_BASE_URL") or END_POINT
    from openai import OpenAI

    return OpenAI(api_key=key, base_url=None if endpoint == "Your API Endpoint" else endpoint)


def judge_answers(run, reference, questions, predictions, model):
    cache = run / "aeqa_judgments.json"
    saved = read_json(cache) if cache.exists() else {}
    client = None
    marks = {}
    for qid, answer in predictions.items():
        prompt = build_prompt(reference, questions[qid], answer)
        record = saved.get(qid, {})
        if record.get("judge") != model or record.get("prompt") != prompt:
            if client is None:
                client = make_client()
            result = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=0.2, seed=1234, max_tokens=32,
            )
            mark = parse_mark(result.choices[0].message.content)
            record = saved[qid] = {"judge": model, "prompt": prompt, "mark": mark}
            cache.write_text(json.dumps(saved, indent=2))
        marks[qid] = record["mark"]
    return marks


def compute_scores(marks, lengths, references, failures):
    """Average the question-wise scores, applying the path penalty before averaging."""
    rows = {}
    for qid, distance in lengths.items():
        mark = marks.get(qid)
        if type(mark) is not int or not 1 <= mark <= 5:
            raise ValueError(f"Missing or invalid 1-5 mark for {qid}")
        gt = references[qid]
        score = 25 * (mark - 1)
        rows[qid] = {
            "mark": mark, "path_m": distance, "reference_m": gt,
            "llm_match": score, "llm_match_spl": score * gt / max(gt, distance),
        }
    for qid in sorted(failures):
        rows[qid] = {"mark": None, "llm_match": 0, "llm_match_spl": 0}
    return {
        "llm_match": mean(row["llm_match"] for row in rows.values()),
        "llm_match_spl": mean(row["llm_match_spl"] for row in rows.values()),
        "episodes": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Output directory for a single seed")
    parser.add_argument("--reference", type=Path, required=True, help="3D-Mem-AEQA-Eval root")
    parser.add_argument("--judge", help=f"Judge name (OpenAI default: {DEFAULT_JUDGE})")
    parser.add_argument("--marks", type=Path, help="External JSON mapping question IDs to 1-5 marks")
    parser.add_argument("--check-only", action="store_true", help="Verify run and reference coverage offline")
    args = parser.parse_args(argv)
    if args.marks and not args.judge:
        parser.error("--marks requires the external judge's name via --judge")
    try:
        predictions, lengths, failures = load_run(args.run)
        data = args.reference / "data"
        questions = {q["question_id"]: q for q in read_json(data / "open-eqa-184.json")}
        references = read_json(data / "gt_path_length.json")
        attempted = set(predictions) | failures
        if attempted - questions.keys():
            raise ValueError(f"Questions outside the 184 subset: {sorted(attempted - questions.keys())}")
        for qid in predictions:
            gt = references.get(qid)
            if gt is None or not math.isfinite(gt) or gt <= 0:
                raise ValueError(f"Missing or invalid reference length for {qid}")
        model = args.judge or DEFAULT_JUDGE
        summary = {
            "judge": model, "source": "external" if args.marks else "openai",
            "attempted": len(attempted), "total": len(questions),
            "complete": len(attempted) == len(questions),
            "answered": len(predictions), "failed": len(failures), "failure_score": 0,
        }
        if args.check_only:
            print(json.dumps(summary, indent=2))
            return
        if args.marks:
            marks = read_json(args.marks)
            filename = "aeqa_scores_external.json"
        else:
            marks = judge_answers(args.run, args.reference, questions, predictions, model)
            filename = "aeqa_scores.json"
        report = compute_scores(marks, lengths, references, failures)
        (args.run / filename).write_text(json.dumps({**summary, **report}, indent=2) + "\n")
        print(json.dumps({**summary, "llm_match": report["llm_match"],
                          "llm_match_spl": report["llm_match_spl"]}, indent=2))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
