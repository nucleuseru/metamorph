"""Boundary tests ensuring voice and server/session startup do not eagerly import video."""

from __future__ import annotations

import json
import subprocess
import sys


def test_voice_and_session_manager_do_not_eagerly_import_video_modules() -> None:
    """Slim `:voice` runtime must not pull in `metamorph_engine.video` modules."""
    script = (
        "import json, sys\n"
        "import metamorph_engine.voice.dsp\n"
        "import metamorph_engine.voice.seedvc\n"
        "import metamorph_engine.session.manager\n"
        "forbidden = [\n"
        "    name for name in sys.modules\n"
        "    if name.startswith((\n"
        "        'metamorph_engine.video.joyai',\n"
        "        'metamorph_engine.video.codecs',\n"
        "        'metamorph_engine.video.accel',\n"
        "        'metamorph_engine.video.cache',\n"
        "        'metamorph_engine.video.mock',\n"
        "    ))\n"
        "]\n"
        "print(json.dumps(forbidden))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(res.stdout) == []
