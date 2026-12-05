"""Our code for the SiClink competition. `src/` is the unmodified official package."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "raw" / "unz" / "siclink_chinese_character_decoding_dataset"
FONT = ROOT / "fonts" / "NotoSansSC-VF.ttf"
ARTIFACTS = ROOT / "artifacts"
