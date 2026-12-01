"""Resolve the separately acquired native study tree."""

import os
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]


def study_root(repository=REPOSITORY):
    return Path(os.environ.get('TTA_STUDY_ROOT', repository / 'inputs' / 'study')).expanduser().resolve()
