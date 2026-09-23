"""阶段二入口：python scripts/generate_data.py --help。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_engine.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
