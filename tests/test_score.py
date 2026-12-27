import contextlib
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

from score_aeqa import compute_scores, judge_answers, load_run, main, make_client, parse_mark


class ScoreTest(unittest.TestCase):
    def test_per_question_penalty_and_failure(self):
        result = compute_scores(
            {"a": 5, "b": 3, "c": 1},
            {"a": 20, "b": 0, "c": 1},
            {"a": 10, "b": 8, "c": 2},
            {"d"},
        )
        self.assertEqual(result["llm_match"], 37.5)
        self.assertEqual(result["llm_match_spl"], 25)
        self.assertIsNone(result["episodes"]["d"]["mark"])

    @patch.dict("os.environ", {"OPENAI_API_KEY": ""})
    @patch("src.const.OPENAI_KEY", "Your API Key")
    def test_missing_credentials(self):
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            make_client()

    def test_invalid_or_missing_mark(self):
        for marks in ({}, {"a": 0}, {"a": 6}, {"a": 3.5}):
            with self.assertRaisesRegex(ValueError, "mark"):
                compute_scores(marks, {"a": 1}, {"a": 2}, set())
        self.assertEqual(parse_mark("Your mark: 4\n"), 4)
        self.assertEqual(parse_mark("5"), 5)
        with self.assertRaises(ValueError):
            parse_mark("Your mark: 10")

    def test_external_marks_for_split_and_missing_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            ids = [{"question_id": qid} for qid in ["a", "b", "c"]]
            (root / "data/open-eqa-184.json").write_text(json.dumps(ids))
            (root / "data/gt_path_length.json").write_text('{"a": 1}')
            (root / "gpt_answer_0.0_0.5.json").write_text('[{"question_id":"a","answer":"red"}]')
            (root / "fail_list_0.0_0.5.pkl").write_bytes(pickle.dumps(["b"]))
            path = root / "path_length_list_0.0_0.5.pkl"
            path.write_bytes(pickle.dumps({}))
            with self.assertRaisesRegex(ValueError, "walked distance"):
                load_run(root)
            path.write_bytes(pickle.dumps({"a": 2.0}))
            marks = root / "marks.json"
            marks.write_text('{"a": 5}')
            args = [tmp, "--reference", tmp, "--marks", str(marks), "--judge", "external-test"]
            with contextlib.redirect_stdout(io.StringIO()):
                main(args)
            report = json.loads((root / "aeqa_scores_external.json").read_text())
            self.assertFalse(report["complete"])
            self.assertEqual(report["attempted"], 2)
            self.assertEqual(report["source"], "external")
            self.assertEqual(report["llm_match_spl"], 25)
            self.assertFalse((root / "aeqa_scores.json").exists())

    @patch("score_aeqa.make_client")
    def test_openai_prompt_and_resume(self, make_client):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "prompts").mkdir()
            (root / "prompts/mmbench-extra.txt").write_text(
                "{question} {answer} {extra_answers} {prediction}"
            )
            item = {"question": "Where?", "answer": "On desk", "extra_answers": ["Desk"]}
            create = make_client.return_value.chat.completions.create
            create.return_value.choices[0].message.content = "Your mark: 5"
            args = (root, root, {"a": item}, {"a": "Desk. fragment"}, "gpt-4")
            self.assertEqual(judge_answers(*args), {"a": 5})
            self.assertEqual(judge_answers(*args), {"a": 5})
            create.assert_called_once_with(
                model="gpt-4",
                messages=[{"role": "user", "content": "Where? On desk ['Desk'] Desk."}],
                temperature=0.2, seed=1234, max_tokens=32,
            )


if __name__ == "__main__":
    unittest.main()
