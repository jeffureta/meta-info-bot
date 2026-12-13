import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from metactl import AuthMissingError
from metactl.config import check_key_permissions, load_api_key, save_api_key


class TestConfig(unittest.TestCase):
    def test_env_var_takes_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "openrouter.key"
            key_file.write_text("file-key\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "env-key"}):
                self.assertEqual(load_api_key(key_path=key_file), "env-key")

    def test_save_and_load_key_with_0600_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "nested" / "openrouter.key"
            save_api_key("test-secret-key", key_path=key_file)
            mode = stat.S_IMODE(key_file.stat().st_mode)
            self.assertEqual(mode, 0o600)
            self.assertTrue(check_key_permissions(key_file))
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(load_api_key(key_path=key_file), "test-secret-key")

    def test_missing_key_raises_auth_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.key"
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(AuthMissingError) as ctx:
                    load_api_key(key_path=missing)
                self.assertEqual(ctx.exception.exit_code, 3)


if __name__ == "__main__":
    unittest.main()
