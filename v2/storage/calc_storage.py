"""Calculator storage — «Вводный этап» (`calc_intro`).

One row per owner: a team member works in the owner's intro
(`project_members.resolve_primary_owner`). The table is created by
migrations/002_product_calc.sql and 003_calc_intro_sliders.sql — not by code.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Optional

import asyncpg

# Columns the page writes — the whole intro on every save.
INTRO_COLUMNS: tuple[str, ...] = (
    "market",
    "has_residency",
    "contour",
    "company_state",
    "capital_usd",
    "target_profit_usd",
    "net_margin_pct",
    "target_roi_pct",
    "sale_price_usd",
    "turnover_days",
    "current_step",
)

_RETURNING = ", ".join((*INTRO_COLUMNS, "completed_at", "updated_at"))


def _db_value(value: Any) -> Any:
    """A float goes to `numeric` as typed: asyncpg converts it exactly, so
    0.1 would land as 0.1000000000000000055511151231257827…"""
    return Decimal(repr(value)) if isinstance(value, float) else value


async def get_intro(pool: asyncpg.Pool, owner_id: int) -> Optional[dict[str, Any]]:
    """The owner's intro, or None if nothing has been saved yet."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            f"SELECT {_RETURNING} FROM calc_intro WHERE user_id = $1",
            owner_id,
        )
    return dict(row) if row else None


async def save_intro(
    pool: asyncpg.Pool, owner_id: int, values: dict[str, Any], *, start_calc: bool = False,
) -> dict[str, Any]:
    """Create or overwrite the owner's intro with `values` (all of INTRO_COLUMNS).

    `start_calc` — «Начать просчёт товара»: the same write also stamps
    `completed_at`, which keeps the first click.
    """
    cols = ", ".join(INTRO_COLUMNS)
    params = ", ".join(f"${i}" for i in range(2, len(INTRO_COLUMNS) + 2))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in INTRO_COLUMNS)
    start = f"${len(INTRO_COLUMNS) + 2}::boolean"
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            f"""
            INSERT INTO calc_intro (user_id, {cols}, completed_at)
            VALUES ($1, {params}, CASE WHEN {start} THEN now() END)
            ON CONFLICT (user_id) DO UPDATE SET
                {updates},
                completed_at = CASE WHEN {start}
                                    THEN COALESCE(calc_intro.completed_at, now())
                                    ELSE calc_intro.completed_at END,
                updated_at = now()
            RETURNING {_RETURNING}
            """,
            owner_id, *(_db_value(values[c]) for c in INTRO_COLUMNS), start_calc,
        )
    return dict(row)
