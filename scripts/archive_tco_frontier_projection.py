"""Verify and mirror complete local projection runs and independent score receipts."""
from pathlib import Path
from unittest.mock import patch

import archive_tco_fixed_camera as archive
from tco_frontier_projection_stage import PRIVATE, PUBLIC, REGISTER


if __name__=="__main__":
    for attempt in (PRIVATE/"cases").glob("*/attempt*"):
        if not (attempt/"terminal.json").is_file():
            raise RuntimeError(f"Wait for the active attempt before taking an immutable snapshot: {attempt}")
    mirror=Path("E:/ResearchData/TCO/research_results/tco_frontier_v1/projection")
    with patch.multiple(archive, PRIVATE=PRIVATE, PUBLIC=PUBLIC, MANIFEST=REGISTER, MIRROR=mirror):
        archive.archive()
