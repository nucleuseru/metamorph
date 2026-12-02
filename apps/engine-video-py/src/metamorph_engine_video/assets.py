"""Reference image asset loading, validation, and decoding."""

from __future__ import annotations

import asyncio
import io

from metamorph_shared.assets import AssetError, BaseAssetLoader
from PIL import Image, UnidentifiedImageError

from metamorph_engine_video.config import VideoEngineSettings


def _decode_image_sync(data: bytes) -> Image.Image:
    if not data:
        raise AssetError("Empty reference image payload.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise AssetError(f"Invalid reference image: {exc}") from exc


class VideoAssetLoader(BaseAssetLoader):
    """Async loader & validator for URL, base64, and multipart reference images."""

    _settings: VideoEngineSettings

    async def load_ref_image(
        self,
        *,
        url: str | None = None,
        b64: str | None = None,
        raw_bytes: bytes | None = None,
    ) -> Image.Image:
        """Load and decode a reference image into an RGB PIL Image."""
        data = await self.resolve_bytes(
            url=url,
            b64=b64,
            raw_bytes=raw_bytes,
            max_bytes=self._settings.max_ref_image_bytes,
            label="Reference image",
        )
        return await asyncio.to_thread(_decode_image_sync, data)
