"""External media providers for WeChatAgent (Voice HTTP / MiniMax TTS & Z-Image-Turbo HTTP 18082)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import struct
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("wechat_agent.providers")


class FishAudioVoiceProvider:
    """Hybrid VoiceProvider: Fish Audio Cloud TTS (`v1/tts`, 0 VRAM) + local CPU SenseVoice ASR (port 18081)."""

    name = "fish_audio_voice"

    def __init__(
        self,
        *,
        api_key: str = "",
        secrets_path: Path | None = None,
        api_url: str = "https://api.fish.audio/v1/tts",
        reference_id: str = "",
        model: str = "",
        asr_url: str = "http://127.0.0.1:18081",
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.reference_id = reference_id.strip()
        self.model = model.strip()
        self.asr_url = asr_url.rstrip("/")
        self._api_key = (api_key or os.getenv("FISH_API_KEY") or "").strip()
        if not self._api_key and secrets_path and Path(secrets_path).exists():
            try:
                sec = json.loads(Path(secrets_path).read_text(encoding="utf-8"))
                self._api_key = str(sec.get("fish_api_key") or sec.get("api_key") or "").strip()
            except Exception as e:
                logger.warning("Failed reading Fish Audio secrets %s: %r", secrets_path, e)
        self._fallback = LocalHttpVoiceProvider(self.asr_url)
        self._healthy = bool(self._api_key)

    async def health(self) -> bool:
        return bool(self._api_key)

    async def tts(self, text: str, *, speed: float = 1.0) -> bytes | None:
        txt = (text or "").strip()
        if not txt or not self._api_key:
            return None
        spd = max(0.85, min(1.25, float(speed or 1.0)))
        payload: dict[str, Any] = {
            "text": txt,
            "format": "wav",
            "sample_rate": 24000,
            "temperature": 0.9,
            "top_p": 0.85,
            "prosody": {"speed": round(spd, 2), "volume": 0},
        }
        if self.reference_id:
            payload["reference_id"] = self.reference_id
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self.model:
            headers["model"] = self.model

        for attempt in range(1, 4):
            try:
                async with httpx.AsyncClient(timeout=25.0) as c:
                    r = await c.post(self.api_url, json=payload, headers=headers)
                    if r.status_code == 200 and r.content and len(r.content) > 1000:
                        self._healthy = True
                        raw = r.content
                        # Patch Fish Audio streaming WAV placeholder chunk sizes (0xffffffff) so WeChat SILK reads exact duration
                        if len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and raw[36:40] == b"data":
                            raw = (
                                b"RIFF"
                                + struct.pack("<I", len(raw) - 8)
                                + raw[8:40]
                                + struct.pack("<I", len(raw) - 44)
                                + raw[44:]
                            )
                        return raw
                    logger.warning("Fish Audio TTS attempt %d/3 HTTP %s: %s", attempt, r.status_code, r.text[:200])
                    if r.status_code in (400, 401, 402, 403, 404):
                        return None
            except Exception as e:
                logger.warning("Fish Audio TTS attempt %d/3 failed: %r", attempt, e)
            if attempt < 3:
                await asyncio.sleep(0.5 * attempt)
        return None

    async def asr(self, audio_b64: str) -> str:
        return await self._fallback.asr(audio_b64)


class MiniMaxVoiceProvider:
    """Hybrid VoiceProvider: MiniMax Cloud TTS (`t2a_v2`, 0 VRAM) + local CPU SenseVoice ASR (port 18081)."""

    name = "minimax_voice"

    def __init__(
        self,
        *,
        api_key: str = "",
        secrets_path: Path | None = None,
        api_url: str = "https://api.minimaxi.com/v1/t2a_v2",
        model: str = "speech-2.6-hd",
        voice_id: str = "Chinese (Mandarin)_Warm_Girl",
        speed: float = 1.0,
        vol: float = 1.0,
        pitch: int = 0,
        asr_url: str = "http://127.0.0.1:18081",
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.model = model
        self.voice_id = voice_id
        self.speed = float(speed)
        self.vol = float(vol)
        self.pitch = int(pitch)
        self.asr_url = asr_url.rstrip("/")
        self._api_key = (api_key or os.getenv("MINIMAX_API_KEY") or "").strip()
        if not self._api_key and secrets_path and Path(secrets_path).exists():
            try:
                sec = json.loads(Path(secrets_path).read_text(encoding="utf-8"))
                self._api_key = str(sec.get("api_key") or "").strip()
            except Exception as e:
                logger.warning("Failed reading voice secrets %s: %r", secrets_path, e)
        self._fallback = LocalHttpVoiceProvider(self.asr_url)
        self._healthy = bool(self._api_key)

    async def health(self) -> bool:
        return bool(self._api_key) or await self._fallback.health()

    async def tts(self, text: str) -> bytes | None:
        txt = (text or "").strip()
        if not txt:
            return None
        if self._api_key:
            payload = {
                "model": self.model,
                "text": txt,
                "stream": False,
                "voice_setting": {
                    "voice_id": self.voice_id,
                    "speed": self.speed,
                    "vol": self.vol,
                    "pitch": self.pitch,
                },
                "audio_setting": {
                    "sample_rate": 24000,
                    "format": "wav",
                    "channel": 1,
                },
            }
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            try:
                async with httpx.AsyncClient(timeout=30.0) as c:
                    r = await c.post(self.api_url, json=payload, headers=headers)
                    if r.status_code == 200:
                        res = r.json() or {}
                        br = res.get("base_resp") or {}
                        audio_hex = (res.get("data") or {}).get("audio") or ""
                        if br.get("status_code") == 0 and audio_hex:
                            self._healthy = True
                            return bytes.fromhex(audio_hex)
                        logger.warning("MiniMax TTS error resp: %s", br)
                    else:
                        logger.warning("MiniMax TTS HTTP %s: %s", r.status_code, r.text[:200])
            except Exception as e:
                logger.warning("MiniMax TTS failed, falling back to local TTS: %r", e)
        return await self._fallback.tts(txt)

    async def asr(self, audio_b64: str) -> str:
        return await self._fallback.asr(audio_b64)


class LocalHttpVoiceProvider:
    """Connects to local ChatTTS + SenseVoice server (port 18081) via VoiceProviderProtocol."""

    name = "local_http_voice"

    def __init__(self, base_url: str = "http://127.0.0.1:18081") -> None:
        self.base_url = base_url.rstrip("/")
        self._healthy = True

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=4.0) as c:
                r = await c.get(f"{self.base_url}/health")
                self._healthy = r.status_code == 200
                return self._healthy
        except Exception:
            self._healthy = False
            return False

    async def tts(self, text: str) -> bytes | None:
        txt = (text or "").strip()
        if not txt:
            return None
        try:
            async with httpx.AsyncClient(timeout=60.0) as c:
                r = await c.post(f"{self.base_url}/tts", json={"text": txt})
                if r.status_code == 200 and r.content:
                    self._healthy = True
                    return r.content
        except Exception as e:
            logger.warning("Local TTS failed: %r", e)
            self._healthy = False
        return None

    async def asr(self, audio_b64: str) -> str:
        if not audio_b64:
            return ""
        try:
            async with httpx.AsyncClient(timeout=30.0) as c:
                r = await c.post(f"{self.base_url}/asr", json={"audio_b64": audio_b64})
                if r.status_code == 200:
                    self._healthy = True
                    return str((r.json() or {}).get("text") or "").strip()
        except Exception as e:
            logger.warning("Local ASR failed: %r", e)
        return ""


class ZImageTurboProvider:
    """Connects to local Z-Image-Turbo server (port 18082) via ImageProviderProtocol.

    Accepts `ref_images` cleanly in the protocol signature so swapping to a ref-image / LoRA
    backend later requires ZERO changes to actions/photo.py!
    """

    name = "zimage_turbo_local"

    def __init__(self, base_url: str = "http://127.0.0.1:18082") -> None:
        self.base_url = base_url.rstrip("/")
        self._healthy = True

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=4.0) as c:
                r = await c.get(f"{self.base_url}/health")
                j = r.json() if r.status_code == 200 else {}
                self._healthy = bool(r.status_code == 200 and j.get("ready", True))
                return self._healthy
        except Exception:
            self._healthy = False
            return False

    async def generate(
        self,
        *,
        prompt: str,
        ref_images: list[Path] | None = None,
        width: int = 768,
        height: int = 1024,
        subject: str = "scene",
    ) -> dict[str, Any] | None:
        ref_paths: list[str] = []
        for rp in (ref_images or []):
            p = Path(rp)
            if p.exists():
                ref_paths.append(str(p.resolve()))
        payload: dict[str, Any] = {
            "prompt": prompt,
            "subject": subject,
            "ref_image_paths": ref_paths,
            "width": width,
            "height": height,
        }
        try:
            async with httpx.AsyncClient(timeout=240.0) as c:
                r = await c.post(f"{self.base_url}/generate", json=payload)
                if r.status_code == 200:
                    j = r.json() or {}
                    if j.get("jpeg_b64"):
                        self._healthy = True
                        return j
        except Exception as e:
            logger.warning("Z-Image-Turbo generate failed: %r", e)
            self._healthy = False
        return None
