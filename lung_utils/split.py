"""Train/validation/test splitting, including a study-level (group) split."""

from typing import Sequence, Tuple

import numpy as np
import pandas as pd


def random_split(
    df: pd.DataFrame, train: float = 0.9, validate: float = 0.0, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows at random (the original notebook behaviour, image level).

    Args:
        df: Rows to split.
        train: Fraction for training.
        validate: Fraction for validation.
        seed: Random seed.

    Returns:
        (train, validate, test) frames, keeping the original index labels.
    """
    perm = np.random.RandomState(seed).permutation(len(df))
    train_end = int(train * len(df))
    validate_end = int(validate * len(df)) + train_end
    return (
        df.iloc[perm[:train_end]],
        df.iloc[perm[train_end:validate_end]],
        df.iloc[perm[validate_end:]],
    )


def group_split(
    df: pd.DataFrame,
    group_col: str,
    train: float = 0.9,
    validate: float = 0.0,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split so that every group (for example a study) lands in exactly one subset.

    Args:
        df: Rows to split; must contain ``group_col``.
        group_col: Column identifying the study or patient.
        train: Approximate fraction of groups for training.
        validate: Approximate fraction of groups for validation.
        seed: Random seed.

    Returns:
        (train, validate, test) frames with no group in more than one of them.

    Raises:
        KeyError: If ``group_col`` is missing.
    """
    if group_col not in df.columns:
        raise KeyError(group_col)
    groups = pd.DataFrame({"g": df[group_col].unique()})
    g_train, g_val, _ = random_split(groups, train, validate, seed)
    in_train = df[group_col].isin(set(g_train["g"]))
    in_val = df[group_col].isin(set(g_val["g"]))
    return df[in_train], df[in_val], df[~in_train & ~in_val]


def shared_groups(frames: Sequence[pd.DataFrame], group_col: str) -> set:
    """Return the groups that appear in more than one frame (leakage check).

    Args:
        frames: Data frames, for example train, validation and test.
        group_col: Column identifying the study or patient.

    Returns:
        Set of group values present in at least two of the frames.
    """
    seen: set = set()
    shared: set = set()
    for frame in frames:
        values = set(frame[group_col])
        shared |= seen & values
        seen |= values
    return shared
