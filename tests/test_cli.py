import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from metactl.cli import main


class TestCLI(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(argv)
        return code, json.loads(buf.getvalue())

    def test_ask_mock_and_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, payload = self._run_cli(
                ["--data-dir", tmp, "--json", "ask", "What is the capital of Japan?", "--mock", "--session", "demo"]
            )
            self.assertEqual(code, 0)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["provider"], "groq")
            self.assertEqual(payload["model"], "llama-3.3-70b-versatile")

            code2, hist = self._run_cli(["--data-dir", tmp, "--json", "history", "--session", "demo"])
            self.assertEqual(code2, 0)
            self.assertEqual(len(hist["messages"]), 2)

    def test_paid_model_blocked_with_exit_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, payload = self._run_cli(
                [
                    "--data-dir",
                    tmp,
                    "--json",
                    "ask",
                    "Test",
                    "--provider",
                    "openrouter",
                    "--model",
                    "meta-llama/llama-3.3-70b-instruct",
                    "--mock",
                ]
            )
            self.assertEqual(code, 2)
            self.assertEqual(payload["error"]["code"], "COST_POLICY_BLOCKED")

    def test_models_and_doctor_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, models = self._run_cli(["--data-dir", tmp, "--json", "models", "--mock"])
            self.assertEqual(code, 0)
            self.assertEqual(models["provider"], "groq")
            self.assertGreaterEqual(len(models["models"]), 1)

            code_or, models_or = self._run_cli(
                ["--data-dir", tmp, "--json", "models", "--provider", "openrouter", "--mock"]
            )
            self.assertEqual(code_or, 0)
            self.assertEqual(models_or["provider"], "openrouter")
            self.assertTrue(models_or["models"][0]["id"].endswith(":free"))

            code_doc, doc = self._run_cli(["--data-dir", tmp, "--json", "doctor"])
            self.assertEqual(code_doc, 0)
            self.assertIn("groq", doc["providers"])
            self.assertIn("openrouter", doc["providers"])


if __name__ == "__main__":
    unittest.main()
