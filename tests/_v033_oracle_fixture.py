"""A compact, DeepInfer-shaped Python package for the v0.3.3 capability oracle (Layer 3).

It reproduces the structures behind the benchmark tasks without any DeepInfer code:
a function-local ``platform.py -> __init__.py`` import closing a cycle, a multiple-inheritance
``InputMetadata`` tree, a 3-file sampler import cycle, ``*Metadata*`` classes plus a class that
only mentions Metadata in its docstring, out-of-scope importers under ``tests/`` and
``examples/``, and a ``_get_runtime_max_model_len`` analogue.
"""

from __future__ import annotations

from pathlib import Path

PKG = "toyinfer"

FILES: dict[str, str] = {
    "toyinfer/__init__.py": "from toyinfer import platform\nfrom toyinfer import logger\n",
    "toyinfer/platform.py": (
        "def current_platform():\n"
        "    import toyinfer  # function-local: closes the __init__ cycle\n"
        "    return toyinfer\n"
    ),
    "toyinfer/logger.py": "import logging\n\nLOG = logging.getLogger('toyinfer')\n",
    "toyinfer/config.py": (
        "import os\n"
        "import toyinfer\n"
        "\n\n"
        "def _get_runtime_max_model_len(max_model_len: int) -> int:\n"
        "    nextn = int(os.environ.get('TOYINFER_USE_NEXTN_DECODE', '0'))\n"
        "    if os.environ.get('TOYINFER_ZERO_OVERHEAD_SCHEDULING') == 'True':\n"
        "        return max_model_len + 2 * (nextn + 1)\n"
        "    return max_model_len + nextn\n"
    ),
    "toyinfer/sequence.py": "import toyinfer\nfrom toyinfer import logger\n",
    "toyinfer/engine/__init__.py": "",
    "toyinfer/engine/llm_engine.py": (
        "import toyinfer\nfrom toyinfer import sequence, config\n"
        "from toyinfer.worker import worker\n"
    ),
    "toyinfer/entrypoints/__init__.py": "",
    "toyinfer/entrypoints/llm.py": "import toyinfer\nfrom toyinfer.engine import llm_engine\n",
    "toyinfer/worker/__init__.py": "",
    "toyinfer/worker/worker.py": (
        "import toyinfer\nfrom toyinfer.model_executor.parallel_utils import parallel_state\n"
    ),
    "toyinfer/worker/base.py": "from toyinfer.worker import worker\n",
    "toyinfer/model_executor/__init__.py": "",
    "toyinfer/model_executor/parallel_utils/__init__.py": "",
    "toyinfer/model_executor/parallel_utils/parallel_state.py": "import toyinfer\nfrom toyinfer import logger\n",
    "toyinfer/model_executor/utils.py": (
        "from toyinfer import logger\nfrom toyinfer.model_executor.parallel_utils import parallel_state\n"
    ),
    "toyinfer/model_executor/layers/__init__.py": "",
    "toyinfer/model_executor/layers/sampler.py": (
        "from toyinfer import sequence\nfrom toyinfer.model_executor.layers import target_sampling\n"
        "from toyinfer.model_executor import utils\n"
    ),
    "toyinfer/model_executor/layers/target_sampling.py": (
        "from toyinfer.model_executor.layers import tile_sampler\nfrom toyinfer.model_executor import utils\n"
    ),
    "toyinfer/model_executor/layers/tile_sampler.py": (
        "def sample():\n"
        "    from toyinfer.model_executor.layers import sampler  # closes the 3-file cycle\n"
        "    return sampler\n"
    ),
    "toyinfer/model_executor/input_metadata/__init__.py": "",
    "toyinfer/model_executor/input_metadata/input_metadata.py": (
        "class InputMetadata:\n    \"\"\"Fields shared by all variants.\"\"\"\n\n\n"
        "class InputMetadataV4(InputMetadata):\n    pass\n\n\n"
        "class InputMetadataVL(InputMetadata):\n    pass\n\n\n"
        "class InputMetadataV4VL(InputMetadataV4, InputMetadataVL):\n    pass\n"
    ),
    "toyinfer/model_executor/model_metadata_utils.py": (
        "class ModelMetadata:\n    pass\n\n\n"
        "class DecodeInputs:\n    \"\"\"Builds Metadata for decode (name lacks the substring).\"\"\"\n"
    ),
    "toyinfer/worker/zos_status.py": "class MetadataZOS:\n    pass\n\n\nclass metadata_cache:\n    pass\n",
    "tests/test_toy.py": "import toyinfer\nfrom toyinfer import sequence\n",
    "examples/demo.py": "import toyinfer\n",
}


def write_fixture(root: Path) -> None:
    for rel, text in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
