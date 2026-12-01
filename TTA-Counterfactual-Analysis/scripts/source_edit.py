"""Apply a source transformation only to the expected unique anchor."""


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'Unexpected source around {before!r}')
    return source.replace(before, after, 1)
