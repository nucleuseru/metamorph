"""Process-wide GStreamer initialization and background GLib MainLoop runner."""

from __future__ import annotations

import importlib
import logging
import threading
from typing import Any

logger = logging.getLogger("metamorph_engine.webrtc.runtime")


def _load_gst_modules() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Import PyGObject GI namespaces for GStreamer WebRTC.

    PyGObject loads typelibs through a `sys.meta_path` dynamic importer (`gi.repository.<NS>`),
    not via attributes on a bare `gi.repository` module, so each namespace must be imported
    directly via `importlib.import_module("gi.repository.<NS>")`.
    """
    gi: Any = importlib.import_module("gi")
    gi.require_version("GLib", "2.0")
    gi.require_version("GObject", "2.0")
    gi.require_version("Gst", "1.0")
    gi.require_version("GstApp", "1.0")
    gi.require_version("GstSdp", "1.0")
    gi.require_version("GstWebRTC", "1.0")
    gi.require_version("GstVideo", "1.0")
    return (
        importlib.import_module("gi.repository.GLib"),
        importlib.import_module("gi.repository.GObject"),
        importlib.import_module("gi.repository.Gst"),
        importlib.import_module("gi.repository.GstApp"),
        importlib.import_module("gi.repository.GstSdp"),
        importlib.import_module("gi.repository.GstWebRTC"),
        importlib.import_module("gi.repository.GstVideo"),
    )


def assert_gstreamer_available(
    required_elements: tuple[str, ...] = ("webrtcbin",),
) -> str:
    """Load PyGObject/GStreamer and raise with full diagnostics if anything is missing."""
    _, _, gst, _, _, _, _ = _load_gst_modules()
    if not gst.is_initialized():
        gst.init(None)
    missing = [name for name in required_elements if gst.ElementFactory.find(name) is None]
    if missing:
        raise RuntimeError(
            f"Missing required GStreamer element(s) ({gst.version_string()}): {', '.join(missing)}"
        )
    return str(gst.version_string())


def is_gstreamer_available() -> bool:
    """Return True when PyGObject and GStreamer `webrtcbin` are installed and loadable."""
    try:
        assert_gstreamer_available(("webrtcbin",))
        return True
    except Exception as exc:
        logger.debug("GStreamer WebRTC runtime unavailable: %s", exc, exc_info=True)
        return False


class GstRuntime:
    """Thread-safe singleton owning `Gst.init` and a single daemon `GLib.MainLoop` thread."""

    _lock = threading.Lock()
    _instance: GstRuntime | None = None

    def __init__(self) -> None:
        (
            self.GLib,
            self.GObject,
            self.Gst,
            self.GstApp,
            self.GstSdp,
            self.GstWebRTC,
            self.GstVideo,
        ) = _load_gst_modules()
        if not self.Gst.is_initialized():
            self.Gst.init(None)
        self._loop: Any = self.GLib.MainLoop()
        self._thread: threading.Thread | None = None
        self._started = False

    @classmethod
    def get(cls) -> GstRuntime:
        """Return the singleton runtime, starting the GLib main loop thread if needed."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            cls._instance.ensure_running()
            return cls._instance

    @classmethod
    def stop_if_running(cls) -> None:
        """Stop the shared GLib main loop thread during process shutdown."""
        with cls._lock:
            inst = cls._instance
            cls._instance = None
        if inst is not None:
            inst.stop()

    def ensure_running(self) -> None:
        """Ensure the background GLib MainLoop thread is active."""
        if self._started and self._thread is not None and self._thread.is_alive():
            return
        self._started = True

        def _run() -> None:
            try:
                self._loop.run()
            except Exception:
                logger.exception("GLib MainLoop exited with exception")

        self._thread = threading.Thread(target=_run, name="gst-glib-mainloop", daemon=True)
        self._thread.start()
        logger.info("Started GStreamer runtime (%s)", self.Gst.version_string())

    def stop(self) -> None:
        """Quit the GLib MainLoop and wait briefly for thread termination."""
        if not self._started:
            return
        self._started = False
        try:
            if self._loop.is_running():
                self._loop.quit()
        except Exception:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
