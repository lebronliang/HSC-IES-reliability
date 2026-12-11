"""Portable locations for the paired code and data directories."""
import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get('HSC_IES_DATA', CODE_ROOT.parent / 'data')).expanduser().resolve()
CATALOG_PATH = CODE_ROOT / 'config/action_catalog.json'
SCHEMA_ROOT = CODE_ROOT / 'config/case_schemas'
MANIFEST_PATH = CODE_ROOT / 'config/data_manifest.json'
