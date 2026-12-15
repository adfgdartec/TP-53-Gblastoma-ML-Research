"""Schema contracts for the two tables that cross every module boundary.

`static` -- one row per ICU stay:
    stay_id, year_group, baseline covariates, first-block observations (`x0_*`),
    a0, ever_workup, first_workup_t (-1 if never), y (1 = bad outcome).

`long` -- one row per (stay_id, block):
    observations (NaN if unmeasured), measurement masks (`m_*`), at_risk, a, wres,
    worked, done, last.

Validation runs at every boundary rather than once at load, because the tables are
resampled (bootstrap), subset (splits) and rebuilt (simulator) in between, and each of
those operations has its own way of breaking the contract.
"""
from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from mtg.utils.errors import SchemaError

STATIC_REQUIRED: Final[tuple[str, ...]] = (
    "stay_id", "year_group", "a0", "ever_workup", "first_workup_t", "y",
)
LONG_REQUIRED: Final[tuple[str, ...]] = (
    "stay_id", "t", "at_risk", "a", "wres", "worked", "done", "last",
)
_BINARY_STATIC: Final[tuple[str, ...]] = ("a0", "ever_workup", "y")
_BINARY_LONG: Final[tuple[str, ...]] = ("at_risk", "a", "worked", "done", "last")


def _require_columns(df: pd.DataFrame, required: tuple[str, ...], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"{name} is missing required columns: {missing}")


def _require_binary(df: pd.DataFrame, cols: tuple[str, ...], name: str) -> None:
    for col in cols:
        if col not in df.columns:
            continue
        values = pd.unique(df[col].dropna())
        bad = [v for v in values if v not in (0, 1, True, False)]
        if bad:
            raise SchemaError(
                f"{name}.{col} must be binary, found {sorted(bad, key=str)[:5]}",
                df.loc[df[col].isin(bad)].head(20),
            )


def validate_static(static: pd.DataFrame) -> None:
    """Check the one-row-per-stay contract.

    Raises:
        SchemaError: on a missing column, a duplicate stay_id, a non-binary indicator,
            or a `first_workup_t` inconsistent with `ever_workup`.
    """
    _require_columns(static, STATIC_REQUIRED, "static")
    dup = static.loc[static["stay_id"].duplicated(keep=False)]
    if len(dup):
        raise SchemaError(f"static.stay_id is not unique ({dup['stay_id'].nunique()} repeated)", dup.head(20))
    _require_binary(static, _BINARY_STATIC, "static")

    never = static["ever_workup"] == 0
    bad_never = static.loc[never & (static["first_workup_t"] != -1)]
    if len(bad_never):
        raise SchemaError(
            f"{len(bad_never)} stays have ever_workup=0 but first_workup_t != -1", bad_never.head(20)
        )
    bad_ever = static.loc[(~never) & (static["first_workup_t"] < 0)]
    if len(bad_ever):
        raise SchemaError(
            f"{len(bad_ever)} stays have ever_workup=1 but no first_workup_t", bad_ever.head(20)
        )
    bad_a0 = static.loc[(static["a0"] == 1) & (static["first_workup_t"] != 0)]
    if len(bad_a0):
        raise SchemaError(
            f"{len(bad_a0)} stays have a0=1 but first_workup_t != 0; the exposure timing "
            "that defines E1 is wrong for these rows",
            bad_a0.head(20),
        )


def validate_long(long: pd.DataFrame) -> None:
    """Check the one-row-per-stay-block contract.

    Enforces, in addition to the obvious uniqueness and binary checks:

    * block indices are contiguous from zero within every stay. A gap makes the
      backward pass in fitted-Q evaluation silently reindex to NaN, which propagates
      into a value estimate rather than raising.
    * no action is taken while the stay is not at risk.
    * exactly one terminal row per stay, and it is the row with the largest block index.

    Raises:
        SchemaError: with the offending rows attached.
    """
    _require_columns(long, LONG_REQUIRED, "long")
    dup = long.loc[long.duplicated(["stay_id", "t"], keep=False)]
    if len(dup):
        raise SchemaError(f"long has {len(dup)} rows with duplicate (stay_id, t)", dup.head(20))
    _require_binary(long, _BINARY_LONG, "long")

    if (long["t"] < 0).any():
        raise SchemaError("long.t contains negative block indices", long.loc[long["t"] < 0].head(20))

    grouped = long.groupby("stay_id", sort=False)["t"]
    starts = grouped.min()
    spans = grouped.max() - starts + 1
    counts = grouped.count()
    broken = starts.index[(starts != 0) | (spans != counts)]
    if len(broken):
        raise SchemaError(
            f"{len(broken)} stays have block indices that are not contiguous from zero",
            long.loc[long["stay_id"].isin(broken[:5])].sort_values(["stay_id", "t"]).head(30),
        )

    acted_not_at_risk = long.loc[(long["at_risk"] == 0) & (long["a"] == 1)]
    if len(acted_not_at_risk):
        raise SchemaError(
            f"{len(acted_not_at_risk)} rows record a workup while not at risk", acted_not_at_risk.head(20)
        )

    last_counts = long.groupby("stay_id", sort=False)["last"].sum()
    bad_last = last_counts.index[last_counts != 1]
    if len(bad_last):
        raise SchemaError(
            f"{len(bad_last)} stays do not have exactly one terminal row",
            long.loc[long["stay_id"].isin(bad_last[:5])].sort_values(["stay_id", "t"]).head(30),
        )
    last_rows = long.loc[long["last"] == 1, ["stay_id", "t"]].set_index("stay_id")["t"]
    max_t = grouped.max()
    misplaced = last_rows.index[last_rows != max_t.reindex(last_rows.index)]
    if len(misplaced):
        raise SchemaError(
            f"{len(misplaced)} stays mark a terminal row that is not the final block",
            long.loc[long["stay_id"].isin(misplaced[:5])].sort_values(["stay_id", "t"]).head(30),
        )


def validate_pair(static: pd.DataFrame, long: pd.DataFrame) -> None:
    """Validate both tables and the referential integrity between them.

    This is the function every module boundary calls. It is deliberately strict: the
    cost of a false alarm is a developer reading an error message, and the cost of a
    miss is an untraceable number in a manuscript.
    """
    validate_static(static)
    validate_long(long)

    static_ids = set(static["stay_id"])
    long_ids = set(long["stay_id"])
    orphans = long_ids - static_ids
    if orphans:
        raise SchemaError(
            f"long contains {len(orphans)} stays absent from static",
            long.loc[long["stay_id"].isin(list(orphans)[:5])].head(20),
        )
    missing = static_ids - long_ids
    if missing:
        raise SchemaError(
            f"static contains {len(missing)} stays with no rows in long",
            static.loc[static["stay_id"].isin(list(missing)[:5])].head(20),
        )

    first_a = (
        long.loc[long["a"] == 1].groupby("stay_id", sort=False)["t"].min().rename("observed_first")
    )
    declared = static.set_index("stay_id")["first_workup_t"]
    joined = pd.concat([declared, first_a], axis=1)
    observed = joined["observed_first"]
    stated = joined["first_workup_t"]
    mismatch = joined.loc[
        np.where(observed.isna(), stated != -1, stated != observed.fillna(-1))
    ]
    if len(mismatch):
        raise SchemaError(
            f"{len(mismatch)} stays disagree between static.first_workup_t and the first "
            "block with a=1 in long",
            mismatch.head(20),
        )
