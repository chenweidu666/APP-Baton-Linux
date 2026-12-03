#!/usr/bin/env python3
"""把 deepseek-asr 引擎补进已安装的 mi-remote voice.py / main.py。幂等；不删 mimo-asr。"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DEEPSEEK_METHODS = '''
    def _transcribe_deepseek_or_fallback(self, prepared):
        """只走 DeepSeek 云端 ASR（见 cloud-asr.json）。"""
        try:
            from . import deepseek_asr

            text = deepseek_asr.transcribe_pcm(prepared, self.sample_rate, self.language)
            if text:
                return text
        except Exception as exc:  # noqa: BLE001
            logger.error("DeepSeek ASR 失败: %s", exc)
            return None
        logger.error("DeepSeek ASR 空结果")
        return None

'''


def _insert_engine_choice(text: str) -> str:
    if '"deepseek-asr"' in text:
        return text
    if '"mimo-asr",' in text:
        return text.replace('"mimo-asr",', '"mimo-asr",\n            "deepseek-asr",', 1)
    old = '''        if engine not in {
            "auto",
            "faster-whisper",
            "sherpa-paraformer",
            "voxtype-paraformer",
        }:'''
    new = '''        if engine not in {
            "auto",
            "faster-whisper",
            "sherpa-paraformer",
            "voxtype-paraformer",
            "deepseek-asr",
        }:'''
    if old in text:
        return text.replace(old, new, 1)
    raise SystemExit("voice.py: 找不到引擎列表锚点")


def _insert_load_model(text: str) -> str:
    if 'self.active_engine == "deepseek-asr"' in text:
        return text
    needle = 'if self.active_engine == "mimo-asr":\n            return True'
    insert = (
        'if self.active_engine == "deepseek-asr":\n            return True\n        '
        + needle
    )
    if needle in text:
        return text.replace(needle, insert, 1)
    marker = '"""检查/加载所选模型'
    idx = text.find(marker)
    if idx == -1:
        raise SystemExit("voice.py: 找不到 load_model")
    after = text.find("if self.active_engine", idx)
    if after == -1:
        raise SystemExit("voice.py: load_model 结构异常")
    line_start = text.rfind("\n", idx, after) + 1
    prefix = text[:line_start]
    suffix = text[line_start:]
    return prefix + '        if self.active_engine == "deepseek-asr":\n            return True\n' + suffix


def _insert_transcribe(text: str) -> str:
    if 'self.active_engine == "deepseek-asr"' in text and "_transcribe_deepseek_or_fallback" in text:
        return text
    block = '''        if self.active_engine == "deepseek-asr":
            return self._transcribe_deepseek_or_fallback(prepared)

'''
    if 'if self.active_engine == "mimo-asr":' in text:
        return text.replace(
            '        if self.active_engine == "mimo-asr":',
            block + '        if self.active_engine == "mimo-asr":',
            1,
        )
    anchor = "        if not self.load_model():\n            return None\n"
    if anchor in text:
        return text.replace(anchor, block + anchor, 1)
    raise SystemExit("voice.py: 找不到 transcribe 锚点")


def _insert_methods(text: str) -> str:
    if "_transcribe_deepseek_or_fallback" in text:
        return text
    marker = "    def save_wav("
    if marker not in text:
        raise SystemExit("voice.py 无 save_wav")
    return text.replace(marker, DEEPSEEK_METHODS + marker, 1)


def _patch_main(text: str) -> str:
    if "deepseek-asr" in text:
        return text
    old = '''        choices=["auto", "faster-whisper", "sherpa-paraformer", "voxtype-paraformer"],
        default="auto",
        help="转写引擎；auto 优先常驻 Sherpa-ONNX Paraformer（默认: auto）",'''
    new = '''        choices=["auto", "faster-whisper", "sherpa-paraformer", "voxtype-paraformer", "deepseek-asr"],
        default="auto",
        help="转写引擎；deepseek-asr 为 DeepSeek 云端；auto 优先 Sherpa Paraformer（默认: auto）",'''
    if old in text:
        return text.replace(old, new, 1)
    old2 = '''        choices=["auto", "faster-whisper", "sherpa-paraformer", "voxtype-paraformer", "mimo-asr"],
        default="auto",
        help="转写引擎；auto 优先常驻 Sherpa-ONNX Paraformer；mimo-asr 为小米云端（默认: auto）",'''
    new2 = '''        choices=["auto", "faster-whisper", "sherpa-paraformer", "voxtype-paraformer", "mimo-asr", "deepseek-asr"],
        default="auto",
        help="转写引擎；deepseek-asr 为 DeepSeek；mimo-asr 为小米云端（默认: auto）",'''
    if old2 in text:
        return text.replace(old2, new2, 1)
    raise SystemExit("main.py: 找不到 --engine choices 锚点")


def main() -> None:
    version = sys.argv[1] if len(sys.argv) > 1 else "0.4.1"
    pkg = (
        Path.home()
        / f".local/share/mi-remote-linux/versions/{version}/lib/python3.12/site-packages/mi_remote_linux"
    )
    if not pkg.is_dir():
        raise SystemExit(f"找不到 {pkg}（可先跑 install-mi-remote）")

    shutil.copy2(ROOT / "deepseek_asr.py", pkg / "deepseek_asr.py")
    voice = pkg / "voice.py"
    main_py = pkg / "main.py"

    voice_text = voice.read_text(encoding="utf-8")
    original = voice_text
    voice_text = _insert_engine_choice(voice_text)
    voice_text = _insert_load_model(voice_text)
    voice_text = _insert_transcribe(voice_text)
    voice_text = _insert_methods(voice_text)
    if voice_text != original:
        voice.write_text(voice_text, encoding="utf-8")
        print(f"已补丁 {voice}")
    else:
        print("voice.py 已含 deepseek-asr")

    main_text = main_py.read_text(encoding="utf-8")
    main_new = _patch_main(main_text)
    if main_new != main_text:
        main_py.write_text(main_new, encoding="utf-8")
        print(f"已补丁 {main_py}")
    else:
        print("main.py 已含 deepseek-asr")

    print("deepseek_asr.py 已安装")


if __name__ == "__main__":
    main()