"""Shared native output naming for synthetic endpoint cells."""


def stem(dataset, corruption, severity, seed):
    return f'amrod_{dataset.lower().replace("-", "_")}_{corruption}_s{severity}_seed{seed}'
