import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import patients
from huggingface_hub.errors import HfHubHTTPError


class Persistence(unittest.TestCase):
    def test_retry_after_limit(self):
        response = httpx.Response(
            429, headers={"ratelimit": '"api";r=0;t=19'}, request=httpx.Request("GET", "https://example.invalid")
        )
        fn = Mock(side_effect=[HfHubHTTPError("temporary", response=response), "ok"])
        with patch.object(patients.time, "sleep") as sleep:
            self.assertEqual(patients.retry_quota(fn)(), "ok")
            sleep.assert_called_once_with(21)

    def test_private_snapshot(self):
        patients.snapshot.cache_clear()
        self.addCleanup(patients.snapshot.cache_clear)
        api = Mock()
        with patch.object(patients, "HfApi", return_value=api):
            api.model_info.return_value = SimpleNamespace(private=False)
            with self.assertRaises(ValueError):
                patients.snapshot()
            sibling = SimpleNamespace(rfilename="exp13/input/dev.json")
            api.model_info.return_value = SimpleNamespace(private=True, sha="version", siblings=[sibling])
            for _ in range(4):
                self.assertEqual(patients.snapshot(), ("version", {sibling.rfilename: sibling}))
            self.assertEqual(api.model_info.call_count, 2)

    def test_never_send_to_public_bucket(self):
        api = Mock()
        api.bucket_info.return_value.private = False
        with patch.object(patients, "BUCKET", "fake"), patch.object(patients, "HfApi", return_value=api):
            with self.assertRaises(ValueError):
                patients.private_upload("invalid", "dest")
            api.batch_bucket_files.assert_not_called()
