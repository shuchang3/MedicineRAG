"""Synthetic fixtures only. Never print matched credentials."""
from unittest import TestCase
from unittest.mock import patch

from scripts.check_public import check


class PublicFilesTest(TestCase):
    def test_paths(self):
        for name in (".env", "deploy/.env", "evals/datasets/corpus.jsonl", "evals/raw/data.csv",
                     "evals/results/history.json", "dump.sql", "models/data.bin"):
            self.assertIn("unexpected path", list(check(name, b"")))
        self.assertEqual(list(check(".env.example", b"POSTGRES_PASSWORD=\nPOSTGRES_PORT=5433")), [])

    def test_credentials(self):
        self.assertIn("API token", list(check("test", b"sk-" + b"x" * 30)))
        self.assertIn("credential assignment", list(check("test", b"password=" + b"x" * 16)))
        with patch("scripts.check_public.local_secrets", return_value=[b"fake-value"]):
            self.assertIn("local credential value", list(check("test", b"copied fake-value")))

    def test_review_records(self):
        self.assertIn("possible patient data", list(check("report.json", b'{"patient_id": "test"}')))
        self.assertIn("possible phone number", list(check("report.csv", b'13' + b'0' * 9)))
