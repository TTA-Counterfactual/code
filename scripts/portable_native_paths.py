"""Relocate archived STFAR configuration paths to a supplied input tree."""

import os
from study_paths import study_root
from pathlib import Path, PurePosixPath, PureWindowsPath


def relocate(value):
    if isinstance(value, dict):
        return {key: relocate(item) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate(item) for item in value]
    if isinstance(value, tuple):
        return tuple(relocate(item) for item in value)
    if isinstance(value, str):
        native = PureWindowsPath(value) if PureWindowsPath(value).drive else PurePosixPath(value.replace('\\', '/'))
        for index, part in enumerate(native.parts[:-1]):
            if native.is_absolute() and part.casefold() == 'tta_od_update_analysis':
                suffix = native.parts[index+1:]
                if '..' in suffix:
                    raise ValueError('Native config path leaves the supplied input tree')
                return Path(os.environ.get('TTA_S1_INPUT', study_root())).joinpath(*suffix).as_posix()
    return value
