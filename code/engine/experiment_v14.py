"""Explicit chronology shared by sampling, uncertainty estimates and caches."""

import os


def episode_hours(case=None):
    value = int((case or {}).get("episode_hours", os.environ.get("IES_EPISODE_HOURS", "24")))
    if value < 24 or value % 24:
        raise ValueError("Independent episodes must contain complete days")
    return value
