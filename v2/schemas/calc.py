"""Pydantic models for /api/v2/calc/* — the calculator's «Вводный этап» (intro).

Value sets mirror the CHECK constraints of `calc_intro`
(migrations/002_product_calc.sql, 003_calc_intro_sliders.sql) and
`lib/intro/config.ts` on the site.
"""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field

Market = Literal["ml-br", "ml-mx", "ml-cl", "ml-global", "amazon-br", "amazon-us"]
Contour = Literal["rented", "own_no_residency", "resident", "resident_partner"]
CompanyState = Literal["SP", "RJ", "MG", "SC", "PR", "BA", "RS", "DF", "OTHER"]

# Postgres numeric accepts NaN and Infinity, and NaN passes `>= 0` there.
Amount = Annotated[float, Field(ge=0, allow_inf_nan=False)]
_SMALLINT_MAX = 32767


class IntroIn(BaseModel):
    """The whole intro as the person entered it — the page sends it on every
    save. Numbers are null until typed: the gray hint in a field isn't data."""
    market: Optional[Market] = None
    has_residency: Optional[bool] = None
    contour: Optional[Contour] = None
    company_state: CompanyState = "SP"
    capital_usd: Optional[Amount] = None
    target_profit_usd: Optional[Amount] = None
    net_margin_pct: Optional[Amount] = None
    target_roi_pct: Optional[Amount] = None
    # Sliders of «Капитал и цель»; null — not moved, the slider sits at its start.
    sale_price_usd: Optional[float] = Field(None, gt=0, allow_inf_nan=False)
    turnover_days: Optional[int] = Field(None, gt=0, le=_SMALLINT_MAX)
    # Step the person is on (from 1) — the page reopens there.
    current_step: int = Field(1, ge=1, le=_SMALLINT_MAX)

    def is_complete(self) -> bool:
        """Everything «Начать просчёт товара» needs — the same rule as the
        page's button: market, residency and contour chosen, the four goal
        numbers above zero."""
        return (
            self.market is not None
            and self.has_residency is not None
            and self.contour is not None
            and all(
                (v or 0) > 0
                for v in (self.capital_usd, self.target_profit_usd, self.net_margin_pct, self.target_roi_pct)
            )
        )


class IntroOut(IntroIn):
    # First click on «Начать просчёт товара»; null — not pressed yet.
    completed_at: Optional[datetime] = None
    updated_at: datetime


class IntroResponse(BaseModel):
    # null — nothing saved yet.
    intro: Optional[IntroOut] = None
