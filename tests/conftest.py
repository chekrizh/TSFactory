import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # tests import each other's helpers

import os  # noqa: E402

os.environ.setdefault("TSF_MEMBER_CACHE", "off")  # tests never use the person's member cache
