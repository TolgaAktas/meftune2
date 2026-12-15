import contextlib
import io
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from research.nemotron_4b import claude_judge as judge


def predictions(path):
    items = []
    for sid, response, ref, finish in [
        ("prose", "PRIVATE WORK</think>The maximum is 300, attained at (50, 75).", "300", "stop"),
        ("empty", "unfinished private work", "3", "length"),
        ("exact", "scratch</think>3", "3", "stop"),
        ("cut", "scratch</think>I think it is four", "2", "length"),
    ]:
        data = {"completion": response, "grade": "invalid_reference" if sid == "prose" else "incorrect",
                "finish_reason": finish}
        items.append({"sample_id": sid, "problem_id": sid, "question": "What is the answer?",
                      "reference": ref, "16k": data, "32k": data})
    path.write_text("".join(json.dumps(r) + "\n" for r in items))
    return {"predictions": str(path), "predictions_sha256": judge.digest(path.read_bytes())}


class ClaudeJudgeTest(unittest.TestCase):
    def test_dry_run_panel_and_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.jsonl"
            cfg = predictions(path)
            panel = judge.load_panel(cfg, "16k", None)
            self.assertEqual(panel["empty"]["route"], "no_final_answer")
            self.assertEqual(panel["exact"]["route"], "exact_match")
            self.assertEqual(panel["prose"]["predicted_answer"], "The maximum is 300, attained at (50, 75).")
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "registered checkpoint"):
                judge.load_panel(cfg, "16k", None)

    def test_truncated_or_malformed_judge_output_cannot_create_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            panel = judge.load_panel(predictions(root / "panel"), "16k", None)
            attempt = root / "attempt-00001"
            attempt.mkdir()
            rows = [
                {**panel["prose"], "judgement": "Judgement: Yes", "finish_reason": "length"},
                {**panel["cut"], "judgement": "Probably no", "finish_reason": "stop"},
            ]
            # Simulate interruption while upstream is writing a record.
            (attempt / "output.jsonl-async").write_bytes(b"".join(judge.encoded(r) + b"\n" for r in rows) + b'{"unfinished"')
            _, counts = judge.summarize(panel, judge.collect(root, panel))
            self.assertEqual(counts["judge_unresolved"], 4)
            self.assertNotIn("panel_accuracy", counts)
            self.assertNotIn("accuracy_on_final_answers", counts)
            self.assertEqual(counts["final_answer_coverage"], 3 / 4)

    def test_no_final_answers_has_zero_coverage_and_undefined_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = judge.load_panel(predictions(Path(tmp) / "panel"), "16k", None)["empty"]
            _, summary = judge.summarize({"empty": empty}, {"empty": {**empty, "correct": False}})
            self.assertEqual(summary["final_answer_coverage"], 0)
            self.assertEqual(summary["correct_final_answers"], 0)
            self.assertIsNone(summary["accuracy_on_final_answers"])
            self.assertEqual(summary["panel_accuracy"], 0)

    def test_explicit_prompt_and_larger_cap_for_one_unfinished_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {**predictions(root / "panel"), "model": "claude-test", "concurrency": 1,
                   "max_output_tokens": 100, "retry_capped_at": 32768, "tracking": {"base_url": "https://local.invalid",
                   "run": "e/p/r", "group": "g", "step": 224, "checkpoint": "abc"}}
            cfgpath = root / "config.json"
            cfgpath.write_text(json.dumps(cfg))
            calls = []

            def simulate(python, work, pending, model, cap, concurrency, key, effort):
                work.mkdir()
                calls.append(([r["sample_id"] for r in pending], cap, key))
                if len(calls) > 1:  # First attempt emulates a legacy run without a per-attempt limit receipt.
                    judge.write_json(work / "settings.json", {"max_output_tokens": cap})
                rows = []
                for row in pending:
                    capped = row["sample_id"] == "cut" and cap == 100
                    rows.append({**row, "judgement": "Still thinking" if capped else "Judgement: No",
                                 "finish_reason": "length" if capped else "stop"})
                (work / "output.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                return 0

            argv = ["judge", "--config", str(cfgpath)]
            with patch.object(judge, "ARTIFACTS", root/"runs"), patch.object(judge, "RUNTIME", cfgpath), \
                 patch.object(judge, "publish_run") as publish, patch.object(judge, "run_nemo", side_effect=simulate), \
                 patch.dict(os.environ, {"ANTHROPIC_API_KEY": "from-environment"}), \
                 patch("sys.stdin.isatty", return_value=True), patch("getpass.getpass", return_value="from-terminal") as prompt, \
                 contextlib.redirect_stdout(io.StringIO()):
                with patch("sys.argv", argv), contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                    judge.main()
                self.assertIn("1 unfinished verdict. Rerun to allow up to 32,768", err.getvalue())
                prompt.assert_not_called()
                self.assertEqual(calls[0][2], "from-environment")
                with patch("sys.argv", argv + ["--prompt-for-key", "--retry-capped-at", "4096"]):
                    judge.main()
                prompt.assert_called_once()
                self.assertEqual(calls[1:], [(["cut"], 4096, "from-terminal")])
                publish.assert_called_once()
            summary = json.loads(next(root.rglob("summary.json")).read_text())
            self.assertEqual((summary["judge_unresolved"], summary["extended_cap_rows"], summary["largest_judge_cap"]),
                             (0, 1, 4096))

    @unittest.skipUnless(judge.RUNTIME.is_file(), "install the optional NeMo judge runtime")
    def test_native_effort_on_wire(self):
        calls = []

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, self.headers["Authorization"], self.headers["anthropic-workspace-id"], body))
                events = [
                    {"type": "message_start", "message": {"id": "msg_test", "type": "message", "role": "assistant",
                     "model": "claude-fable-5-2", "content": [], "stop_reason": None, "stop_sequence": None,
                     "usage": {"input_tokens": 103, "output_tokens": 1}}},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Judgement: Yes"}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                     "usage": {"output_tokens": 28}},
                    {"type": "message_stop"},
                ]
                raw = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            root = Path(tmp)
            panel = judge.load_panel(predictions(root / "panel"), "16k", 1)
            work = root / "attempt-00001"
            try:
                with patch.dict(os.environ, {"ANTHROPIC_WORKSPACE_ID": "wrkspc_test"}):
                    rc = judge.run_nemo(judge.RUNTIME, work, list(panel.values()), "claude-fable-5-2",
                                        32768, 1, "test-key", "xhigh", endpoint=f"http://127.0.0.1:{server.server_port}/v1/")
                self.assertEqual(rc, 0, (work / "nemo.log").read_text()[-3500:])
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual(len(calls), 1)
            path, key, workspace, body = calls[0]
            self.assertEqual((path, key, workspace), ("/v1/messages", "Bearer test-key", "wrkspc_test"))
            self.assertEqual(body["model"], "claude-fable-5-2")
            self.assertEqual(body["output_config"], {"effort": "xhigh"})
            self.assertEqual(body["thinking"], {"type": "adaptive"})
            self.assertEqual(body["max_tokens"], 32768)
            self.assertTrue(body["stream"])
            self.assertFalse({"tools", "temperature", "top_p"} & body.keys())
            self.assertNotIn("PRIVATE WORK", str(body))
            row = judge.collect(root, panel)["prose"]
            self.assertTrue(row["correct"])
            self.assertEqual((row["judge_response_model"], row["judge_output_tokens"]), ("claude-fable-5-2", 28))

    @unittest.skipUnless(judge.RUNTIME.is_file(), "install the optional NeMo judge runtime")
    def test_pinned_nemo_cli_and_resume(self):
        calls = []
        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, self.headers["Authorization"], self.headers["anthropic-workspace-id"], body))
                yes = "maximum is 300" in body["messages"][-1]["content"]
                cap = body.get("max_completion_tokens", body.get("max_tokens"))
                capped = not yes and cap == 1024
                reply = {"id": "test", "object": "chat.completion", "created": 100, "model": "claude-test",
                         "choices": [{"index": 0, "message": {"role": "assistant",
                                      "content": "Reasoning: Compared the answers.\nJudgement: " + ("Yes" if yes else "No")},
                                      "finish_reason": "length" if capped else "stop"}],
                         "usage": {"prompt_tokens": 100, "completion_tokens": 12, "total_tokens": 112}}
                raw = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            root = Path(tmp)
            defaults = judge.yaml.safe_load(Path(judge.__file__).with_suffix(".yaml").read_bytes())
            cfg = {**defaults, **predictions(root / "panel"), "model": "claude-test", "reasoning_effort": None, "concurrency": 2,
                   "tracking": {"base_url": "https://local.invalid", "run": "e/p/r", "group": "g",
                                "step": 224, "checkpoint": "abc"}}
            cfgpath = root / "config.json"
            cfgpath.write_text(json.dumps(cfg))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            real_worker = judge.run_nemo
            def loopback(*args):
                return real_worker(*args, endpoint=f"http://127.0.0.1:{server.server_port}/v1")
            try:
                with patch.object(judge, "ARTIFACTS", root/"runs"), patch.object(judge, "publish_run") as publish, \
                     patch.object(judge, "run_nemo", side_effect=loopback) as worker, \
                     patch.dict(os.environ, {"ANTHROPIC_API_KEY": "judge-fixture-credential-123",
                                             "ANTHROPIC_WORKSPACE_ID": "wrkspc_demo"}), \
                     patch("sys.argv", ["judge", "--config", str(cfgpath)]), contextlib.redirect_stdout(io.StringIO()):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        judge.main()
                    judge.main()
                    judge.main()
                    self.assertEqual(worker.call_count, 2)
                    self.assertEqual(publish.call_count, 2)
                    self.assertEqual(publish.call_args.args[2][0]["eval/checkpoint_step"], 224)
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual([body.get("max_completion_tokens", body.get("max_tokens")) for *_, body in calls],
                             [1024, 1024, 32768])
            self.assertNotIn("judge-fixture-credential-123", next(root.rglob("nemo.log")).read_text())
            for path, auth, workspace, body in calls:
                self.assertEqual((path, auth, workspace), ("/v1/chat/completions", "Bearer judge-fixture-credential-123", "wrkspc_demo"))
                self.assertEqual(body["model"], "claude-test")
                self.assertNotIn("PRIVATE WORK", str(body))
                self.assertNotIn("temperature", body)
                self.assertNotIn("top_p", body)
                self.assertFalse(body.get("tools"))
            summary = json.loads(next(root.rglob("summary.json")).read_text())
            self.assertEqual(summary["panel_accuracy"], 0.5)
            self.assertEqual(summary["accuracy_on_final_answers"], 2/3)
            self.assertEqual(summary["correct_final_answers"], 2)
            self.assertEqual(summary["final_answers"], 3)
            self.assertEqual(summary["final_answer_coverage"], 3/4)
            self.assertEqual(summary["accuracy_on_symbolic_eligible"], 1/3)
            self.assertEqual(summary["length_limited_with_final"], 1)
            self.assertEqual(summary["extended_cap_rows"], 1)
            self.assertEqual(summary["largest_judge_cap"], 32768)
