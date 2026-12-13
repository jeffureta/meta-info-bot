import re
import subprocess
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_USER_PATH_RE = re.compile(r"/Users/[A-Za-z0-9._-]+/")
_SECRET_RE = re.compile(r"sk-or-v1-[A-Za-z0-9]+")


class TestPublicHygiene(unittest.TestCase):
    def test_no_hardcoded_user_paths_or_secrets_in_tracked_files(self) -> None:
        out = subprocess.check_output(["git", "ls-files"], cwd=_REPO_ROOT, text=True)
        for rel in out.splitlines():
            if not rel or rel == "tests/test_hygiene.py":
                continue
            self.assertFalse(rel.endswith(".key"), f"Key file tracked: {rel}")
            self.assertFalse(rel.endswith(".db"), f"DB file tracked: {rel}")
            content = (_REPO_ROOT / rel).read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(_USER_PATH_RE.search(content), f"Hardcoded user path in {rel}")
            self.assertIsNone(_SECRET_RE.search(content), f"Secret token in {rel}")


if __name__ == "__main__":
    unittest.main()
