"""Calculator — «Вводный этап» (intro): market, legal contour and tax, capital
and goal. The page saves the whole intro on every change and reopens on the
step the person stopped at; «Начать просчёт товара» saves it once more and
stamps `completed_at`.

Signed-in users only, each in their own intro; a team member works in the
owner's — the service-wide rule in `project_members.resolve_primary_owner`.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from v2.deps import CurrentUser, current_user, get_pool
from v2.schemas.calc import IntroIn, IntroOut, IntroResponse
from v2.services import project_members as project_members_svc
from v2.storage import calc_storage

router = APIRouter(prefix="/calc", tags=["calc"])


async def _owner_id(pool, user: CurrentUser) -> int:
    """No fallback to the caller's own id: a team member's lookup failing must
    not land their intro in a separate row next to the owner's."""
    if pool is None:
        raise HTTPException(status_code=503, detail="no_db")
    return await project_members_svc.resolve_primary_owner(pool, user.id)


@router.get("/intro", response_model=IntroResponse)
async def get_intro(
    user: CurrentUser = Depends(current_user),
    pool=Depends(get_pool),
):
    """The intro as saved; `intro: null` — nothing saved yet."""
    row = await calc_storage.get_intro(pool, await _owner_id(pool, user))
    return IntroResponse(intro=IntroOut(**row) if row else None)


@router.put("/intro", response_model=IntroResponse)
async def save_intro(
    body: IntroIn,
    user: CurrentUser = Depends(current_user),
    pool=Depends(get_pool),
):
    """Save the whole intro as entered."""
    row = await calc_storage.save_intro(pool, await _owner_id(pool, user), body.model_dump())
    return IntroResponse(intro=IntroOut(**row))


@router.post("/intro/start-calc", response_model=IntroResponse)
async def start_calc(
    body: IntroIn,
    user: CurrentUser = Depends(current_user),
    pool=Depends(get_pool),
):
    """«Начать просчёт товара»: save the intro as entered and stamp
    `completed_at` in one write. 409 `intro_incomplete` — nothing is saved."""
    if not body.is_complete():
        raise HTTPException(status_code=409, detail="intro_incomplete")
    row = await calc_storage.save_intro(
        pool, await _owner_id(pool, user), body.model_dump(), start_calc=True,
    )
    return IntroResponse(intro=IntroOut(**row))
