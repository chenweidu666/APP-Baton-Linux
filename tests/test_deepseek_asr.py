"""DeepSeek ASR 单元测试（不打真实网络、不打印 Key）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "system/patch"))

import deepseek_asr as ds  # noqa: E402


class DeepSeekAsrTests(unittest.TestCase):
    def test_pcm_to_wav(self) -> None:
        samples = np.zeros(1600, dtype=np.int16)
        wav = ds.pcm_to_wav_bytes(samples, 16000)
        self.assertGreater(len(wav), 44)

    def test_transcribe_mock(self) -> None:
        cfg = {
            "provider": "deepseek",
            "asr_url": "https://api.deepseek.com/v1/tools/asr",
            "chat_base_url": "https://api.deepseek.com/v1",
            "api_key": "sk-test",
            "_config_path": "/tmp/x",
        }
        samples = np.zeros(3200, dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud-asr.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            with patch.dict("os.environ", {"MIMO_ASR_CONFIG": str(path)}):
                with patch.object(
                    ds,
                    "_multipart_asr_post",
                    return_value={"text": "hello", "duration_ms": 100},
                ):
                    text = ds.transcribe_pcm(samples, 16000)
        self.assertEqual(text, "hello")

    def test_probe_health_mock(self) -> None:
        cfg = {
            "provider": "deepseek",
            "chat_base_url": "https://api.deepseek.com/v1",
            "api_key": "sk-test",
            "_config_path": "/tmp/x",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud-asr.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            body = json.dumps({"data": [{"id": "deepseek-chat"}]}).encode()
            response = MagicMock()
            response.status = 200
            response.read.return_value = body
            response.__enter__ = lambda s: s
            response.__exit__ = MagicMock(return_value=False)
            with patch.dict("os.environ", {"MIMO_ASR_CONFIG": str(path)}):
                with patch("urllib.request.urlopen", return_value=response):
                    self.assertTrue(ds.probe_health())


if __name__ == "__main__":
    unittest.main()