import sqlite3
import tempfile
import unittest
from pathlib import Path

from metactl.store import SessionStore


class TestSessionStore(unittest.TestCase):
    def test_wal_mode_and_bounded_history_with_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "meta.db"
            store = SessionStore(db_path)
            with sqlite3.connect(db_path) as conn:
                mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(mode.lower(), "wal")

            store.ensure_session("s1", title="Test Session")
            for idx in range(6):
                store.add_message("s1", "user", f"q{idx}")
                store.add_message(
                    "s1",
                    "assistant",
                    f"a{idx}",
                    model="meta-llama/llama-3.3-70b-instruct:free",
                    sources=[{"title": "Wiki", "url": "https://en.wikipedia.org"}],
                )

            recent = store.get_recent_messages("s1", limit=4)
            self.assertEqual(len(recent), 4)
            self.assertEqual(recent[0]["content"], "q4")
            self.assertEqual(recent[-1]["content"], "a5")
            self.assertEqual(recent[-1]["sources"][0]["title"], "Wiki")

            sessions = store.list_sessions()
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["id"], "s1")


if __name__ == "__main__":
    unittest.main()
