from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from urllib.parse import quote
import sqlite3


MANIFEST_TABLE = "longitudinal_profile_manifest"


def read_training_profiles(
    connection: sqlite3.Connection,
    target: str,
) -> dict[str, list[str]]:
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM main.sqlite_master WHERE type = 'table'"
        )
    }
    if MANIFEST_TABLE not in tables:
        raise RuntimeError(
            f"Missing {MANIFEST_TABLE}; rebuild the longitudinal profile manifest first"
        )

    profiles: dict[str, list[str]] = defaultdict(list)
    for entity_id, profile_date, cutoff_date in connection.execute(
        f"""
        SELECT entity_id, profile_date, cutoff_date
        FROM main."{MANIFEST_TABLE}"
        WHERE target = ? AND split = 'train'
        ORDER BY entity_id, profile_date
        """,
        (target,),
    ):
        entity_id = str(entity_id)
        profile_date = str(profile_date)
        cutoff_date = str(cutoff_date)
        if profile_date >= cutoff_date:
            raise ValueError(
                f"Manifest {target}/{entity_id}/{profile_date} is not before "
                f"runtime cutoff {cutoff_date}"
            )
        profiles[entity_id].append(profile_date)

    if not profiles:
        raise ValueError(f"No longitudinal training profiles found for {target}")
    for entity_id, dates in profiles.items():
        if len(dates) != len(set(dates)):
            raise ValueError(f"Duplicate manifest profile dates for {target}/{entity_id}")
    return dict(profiles)


def entity_output_dir(root: Path, entity_id: str) -> Path:
    return root / f"entity-{quote(entity_id, safe='')}" / "train"
