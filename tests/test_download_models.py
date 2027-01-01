"""Offline checks for the release weight downloader."""

from io import BytesIO
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import download_models


class ModelDownloadTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.target = Path(directory.name) / "main.pt"

    def fetch(self):
        download_models.fetch(self.target.parent, self.target.name, 4, sha256(b"test").hexdigest())

    @patch("download_models.urlopen")
    def test_valid_file_is_reused(self, request):
        request.return_value = BytesIO(b"test")
        self.fetch()
        self.fetch()
        self.assertEqual(self.target.read_bytes(), b"test")
        self.assertEqual(request.call_count, 1)

    @patch("download_models.urlopen")
    def test_refuse_corrupt_or_truncated_response(self, request):
        for content in (b"bad!", b"t", b"test-extra"):
            request.return_value = BytesIO(content)
            with self.assertRaises(ValueError):
                self.fetch()
            self.assertFalse(self.target.exists())

    @patch("download_models.urlopen")
    def test_protect_existing_model(self, request):
        self.target.write_bytes(b"mine")
        with self.assertRaises(ValueError):
            self.fetch()
        request.assert_not_called()
        self.assertEqual(self.target.read_bytes(), b"mine")
