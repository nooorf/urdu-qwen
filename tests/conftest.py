"""Settings for every test run: Hugging Face caches go only where the tests mean them to.

On the project's VM, ~/.bashrc exports HF_HOME into another project's folder, which must never be written to
(docs/status.md). Some tests read the real Qwen tokenizer from the Hub cache with local_files_only=True (and skip when
it is absent), and the datasets library writes processing caches for the small JSON files the tests make. So the
tests read from the standard cache, ~/.cache/huggingface, and send datasets' caches to a throwaway folder that is
removed when the run ends. Set before any test module imports datasets or huggingface_hub, which read these
variables once, on import.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")
_datasets_cache = tempfile.mkdtemp(prefix="urdu-qwen-tests-datasets-")
os.environ["HF_DATASETS_CACHE"] = _datasets_cache
atexit.register(shutil.rmtree, _datasets_cache, ignore_errors=True)
