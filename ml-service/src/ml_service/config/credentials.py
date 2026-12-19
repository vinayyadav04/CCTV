"""RTSP credential URL builder, NVR channel generator, and Fernet encryption at rest."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import quote, urlparse, urlunparse

from cryptography.fernet import Fernet, InvalidToken

NvrBrand = Literal["hikvision", "dahua", "cpplus", "uniview"]


def build_rtsp_url(rtsp_url: str, username: str = "", password: str = "") -> str:
    """Inject URL-encoded username/password into an ``rtsp://`` URL if provided."""
    url = rtsp_url.strip()
    user = username.strip()
    pwd = password
    if not url.lower().startswith("rtsp://") or (not user and not pwd):
        return url

    parsed = urlparse(url)
    host = parsed.hostname or ""
    if not host:
        return url
    port = f":{parsed.port}" if parsed.port else ""
    enc_user = quote(user, safe="")
    enc_pass = quote(pwd, safe="")
    auth = f"{enc_user}:{enc_pass}@" if pwd else f"{enc_user}@"
    return urlunparse(parsed._replace(netloc=f"{auth}{host}{port}"))


def build_nvr_rtsp_url(
    brand: NvrBrand,
    ip: str,
    channel: int,
    username: str = "",
    password: str = "",
    port: int = 554,
    substream: bool = True,
) -> str:
    """Generate a brand-specific RTSP URL for an NVR channel."""
    host = ip.strip()
    b = brand.lower()
    if b == "hikvision":
        stream_idx = 2 if substream else 1
        path = f"/Streaming/Channels/{channel}0{stream_idx}"
    elif b in ("dahua", "cpplus"):
        subtype = 1 if substream else 0
        path = f"/cam/realmonitor?channel={channel}&subtype={subtype}"
    elif b == "uniview":
        s_idx = 1 if substream else 0
        path = f"/unicast/c{channel}/s{s_idx}/live"
    else:
        raise ValueError(f"Unsupported NVR brand: {brand}")

    base = f"rtsp://{host}:{port}{path}"
    return build_rtsp_url(base, username=username, password=password)


class CredentialVault:
    """Encrypts/decrypts RTSP URLs containing credentials using Fernet."""

    PREFIX = "enc:"

    def __init__(self, key_path: Path) -> None:
        self._key_path = key_path
        self._fernet = Fernet(self._load_or_create_key(key_path))

    @staticmethod
    def _load_or_create_key(key_path: Path) -> bytes:
        key_path.parent.mkdir(parents=True, exist_ok=True)
        if key_path.exists():
            return key_path.read_bytes().strip()
        key = Fernet.generate_key()
        key_path.write_bytes(key)
        return key

    def encrypt_rtsp_url(self, url: str) -> str:
        """Encrypt ``rtsp://`` URLs that embed a username or password."""
        if not url.lower().startswith("rtsp://") or url.startswith(self.PREFIX):
            return url
        parsed = urlparse(url)
        if not parsed.username and not parsed.password:
            return url
        token = self._fernet.encrypt(url.encode("utf-8")).decode("ascii")
        return f"{self.PREFIX}{token}"

    def decrypt_rtsp_url(self, value: str) -> str:
        """Decrypt ``enc:<token>`` back into the plaintext RTSP URL."""
        if not value.startswith(self.PREFIX):
            return value
        token = value[len(self.PREFIX):].encode("ascii")
        try:
            return self._fernet.decrypt(token).decode("utf-8")
        except InvalidToken:
            return value
