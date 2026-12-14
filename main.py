"""
LatAm Sellers API — entry point: mounts the v2 routers, runs the background
scheduler and serves /health.
"""
from __future__ import annotations

import asyncio
import logging
import os
import os as _os_mod
import time as _time_mod
import sys
from datetime import datetime

# Configure root logger before importing service modules — without an attached
# handler, module-level logger.info(...) calls are silently dropped.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

# Playwright (used by v2/services/ml_scraper.py) needs subprocess support
# from the asyncio loop. On Windows uvicorn defaults to a Selector loop
# which raises NotImplementedError for subprocess_exec. Switch policy
# BEFORE uvicorn picks up the loop.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import psycopg2
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="LatAm Sellers Finance API")

# CORS — allowlist (was "*"). Required for v2 cookie auth (`allow_credentials=True`
# is incompatible with wildcard origin). v1 endpoints use the same allowlist.
# Add new origins via env: CORS_ORIGINS=https://example.com,https://other.com
import os as _os
_extra_origins = [o.strip() for o in _os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
_allowed_origins = list(dict.fromkeys([
    "http://localhost:3001",
    "http://localhost:3000",
    "https://lsprofit.app",
    "https://www.lsprofit.app",
    "https://app.lsprofit.app",
] + _extra_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount v2 router (Finance 2.0)
from v2.app import router as v2_router  # noqa: E402
from v2.db import close_pool, create_pool, get_pool  # noqa: E402
from v2.services import ml_backfill as ml_backfill_svc  # noqa: E402
from v2.services import ml_claims_dispatch as ml_claims_dispatch_svc  # noqa: E402
from v2.services import daily_summary_dispatch as daily_summary_dispatch_svc  # noqa: E402
from v2.services import ml_anomalies as ml_anomalies_svc  # noqa: E402
from v2.services import photo_ab_dispatch as photo_ab_dispatch_svc  # noqa: E402
from v2.services import ml_item_context as ml_item_context_svc  # noqa: E402
from v2.services import ml_messages_dispatch as ml_messages_dispatch_svc  # noqa: E402
from v2.services import ml_notices as ml_notices_svc  # noqa: E402
from v2.services import ml_normalize as ml_normalize_svc  # noqa: E402
from v2.services import ml_oauth as ml_oauth_svc  # noqa: E402
from v2.services import ml_quality as ml_quality_svc  # noqa: E402
from v2.services import ml_questions_dispatch as ml_questions_dispatch_svc  # noqa: E402
from v2.services import ml_scraper  # noqa: E402
from v2.services import ml_scraper_chat  # noqa: E402
from v2.services import ml_user_claims as ml_user_claims_svc  # noqa: E402
from v2.services import ml_user_items as ml_user_items_svc  # noqa: E402
from v2.services import ml_user_promotions as ml_user_promotions_svc  # noqa: E402
from v2.services import ml_user_questions as ml_user_questions_svc  # noqa: E402
from v2.services import ml_account_health as ml_account_health_svc  # noqa: E402
from v2.services import ml_visits as ml_visits_svc  # noqa: E402
from v2.storage import positions_storage  # noqa: E402

app.include_router(v2_router)

# APScheduler for background ML token refresh (every 5h < 6h TTL)
from apscheduler.schedulers.asyncio import AsyncIOScheduler  # noqa: E402
from apscheduler.triggers.cron import CronTrigger  # noqa: E402
from apscheduler.events import (  # noqa: E402
    EVENT_JOB_MAX_INSTANCES,
    EVENT_JOB_EXECUTED,
    EVENT_JOB_ERROR,
)
import asyncio as _asyncio  # noqa: E402
import logging as _logging  # noqa: E402

_ml_scheduler: AsyncIOScheduler | None = None
_ml_log = _logging.getLogger("ml-oauth-scheduler")

# Per-job consecutive-skip counter for stall detection.
# Increments on EVENT_JOB_MAX_INSTANCES, resets on EVENT_JOB_EXECUTED/ERROR.
# When a job hits the threshold, fire a one-shot admin TG alert.
_SCHEDULER_SKIP_ALERT_THRESHOLD = 3
_scheduler_skip_counts: dict[str, int] = {}


def _on_scheduler_event(event) -> None:  # type: ignore[no-untyped-def]
    """APScheduler listener: detects stalled jobs that get skipped repeatedly.

    Catches the exact failure mode of the 2026-05-12 incident — scheduler jobs
    silently logging WARNING "skipped: maximum number of running instances
    reached (1)" for 36+ hours without any other signal. Now this triggers a
    TG admin alert on the 3rd consecutive skip.
    """
    job_id = getattr(event, "job_id", "unknown")
    if event.code == EVENT_JOB_MAX_INSTANCES:
        count = _scheduler_skip_counts.get(job_id, 0) + 1
        _scheduler_skip_counts[job_id] = count
        if count == _SCHEDULER_SKIP_ALERT_THRESHOLD:
            # Fire-and-forget — listener can't await
            from v2.services import tg_admin_alerts as _alerts
            _asyncio.create_task(_alerts.send_admin_alert(
                title="Scheduler job stalled",
                detail=(
                    f"job_id={job_id} skipped {count}x подряд "
                    f"(max_instances=1). Предыдущий запуск не завершился — "
                    f"вероятно pool exhaustion или зависший await. "
                    f"Проверь логи и restart сервиса."
                ),
                severity="error",
                service="apscheduler",
                deduplicate_key=f"scheduler_stall:{job_id}",
            ))
    elif event.code in (EVENT_JOB_EXECUTED, EVENT_JOB_ERROR):
        _scheduler_skip_counts.pop(job_id, None)


async def _refresh_ml_tokens_job() -> None:
    """Wrapper that resolves the pool lazily at fire time."""
    pool = await get_pool()
    result = await ml_oauth_svc.refresh_all_expiring_tokens(pool)
    _ml_log.info(
        "ML token refresh tick: refreshed=%s failed=%s",
        result.get("refreshed"), result.get("failed"),
    )


async def _dispatch_questions_to_tg_job() -> None:
    """Send new UNANSWERED questions to seller's Telegram with AI-suggested
    replies and inline action buttons. Cron-driven (default 5 min)."""
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("Questions dispatch tick skipped: no DB pool")
            return
        result = await ml_questions_dispatch_svc.dispatch_all_users(pool)
        _ml_log.info(
            "Questions dispatch tick: users=%s sent=%s reminded=%s",
            result.get("users"), result.get("sent"), result.get("reminded"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("Questions dispatch job failed: %s", err)


async def _price_revert_check_job() -> None:
    """Verify recent price-shifts still hold on ML (cron, default 5 min).

    Catches the silent-revert path: PUT /items returned 200 OK, but ML's
    pricing-automation rewrote the price back minutes later. Sends a TG
    follow-up so the seller knows their +10% (or similar) didn't stick.
    See v2/services/price_revert_check.py for the full rationale.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("Price-revert check skipped: no DB pool")
            return
        from v2.services import price_revert_check as price_revert_check_svc
        stats = await price_revert_check_svc.run_check_tick(pool)
        if stats.get("checked", 0) > 0:
            _ml_log.info("Price-revert tick: %s", stats)
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("Price-revert job failed: %s", err)


async def _dispatch_claims_to_tg_job() -> None:
    """Send actionable opened claims to seller's Telegram (cron, default 5 min).

    Independent of the legacy ml_notices path — reads ml_user_claims directly
    so a webhook miss or a notice-translation failure doesn't drop claim
    notifications. Only sends claims where _compute_needs_action is True
    (no return record yet, or return parcel arrived back at seller).
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("Claims dispatch tick skipped: no DB pool")
            return
        result = await ml_claims_dispatch_svc.dispatch_all_users(pool)
        _ml_log.info(
            "Claims dispatch tick: users=%s sent=%s skipped=%s",
            result.get("users"), result.get("sent"), result.get("skipped"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("Claims dispatch job failed: %s", err)


async def _dispatch_photo_ab_results_job() -> None:
    """Close photo A/B experiments whose ends_at has passed.

    Hourly cron — selects experiments with status='testing' AND
    ends_at <= NOW(), computes treatment metrics over [started_at, ends_at]
    using the same data sources as daily-summary, sends a TG result
    card, marks status='completed'. ML's data ingestion has its own lag
    so hourly granularity is fine — ends_at being a few minutes past
    the cron tick doesn't change the verdict.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("Photo A/B tick skipped: no DB pool")
            return
        result = await photo_ab_dispatch_svc.dispatch_pending_results(pool)
        if result.get("experiments", 0) > 0:
            _ml_log.info(
                "Photo A/B tick: experiments=%s sent=%s",
                result.get("experiments"), result.get("sent"),
            )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("Photo A/B job failed: %s", err)


async def _dispatch_daily_sales_summary_job() -> None:
    """Send yesterday's sales recap to every seller with notify_daily_sales=TRUE.

    Cron-fires once per day at 23:00 UTC = 20:00 BRT (end-of-Brazil-day).
    Reads vendas/visits/ads caches that other jobs already populate; we
    only aggregate per-day and format for Telegram.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("Daily summary tick skipped: no DB pool")
            return
        result = await daily_summary_dispatch_svc.dispatch_all_users(pool)
        _ml_log.info(
            "Daily summary tick: users=%s sent=%s skipped=%s",
            result.get("users"), result.get("sent"), result.get("skipped"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("Daily summary job failed: %s", err)


async def _dispatch_anomalies_job() -> None:
    """Detect ACOS spike / sales drop / visits drop for yesterday and
    push a single TG card per user.

    Runs at 23:30 UTC = 20:30 BRT — 30 minutes after the daily-summary
    cron so the seller sees the recap card first, then the anomaly
    follow-up if anything actually misbehaved.

    Cache `escalar_anomalies` dedups: re-running the cron does not
    double-ping. Storing happens regardless of TG dispatch state so
    the in-app dashboard shows history.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("Anomalies tick skipped: no DB pool")
            return
        result = await ml_anomalies_svc.dispatch_all_users(pool)
        _ml_log.info(
            "Anomalies tick: users=%s detected=%s new=%s sent=%s",
            result.get("users"), result.get("detected"),
            result.get("new"), result.get("sent"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("Anomalies job failed: %s", err)


async def _dispatch_messages_to_tg_job() -> None:
    """Send buyer order-messages to seller's Telegram (cron, default 5 min).

    Reads ml_notices rows with topic='messages' (populated by ML webhook)
    and dispatches them with rich format: original text + AI translation
    in seller's language + Responder no ML / Abrir no app buttons.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("Messages dispatch tick skipped: no DB pool")
            return
        result = await ml_messages_dispatch_svc.dispatch_all_users(pool)
        _ml_log.info(
            "Messages dispatch tick: users=%s sent=%s",
            result.get("users"), result.get("sent"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("Messages dispatch job failed: %s", err)


async def _warm_finance_cache_job() -> None:
    """Pre-compute finance reports so users don't pay for cold caches.

    Cheap when nothing changed: the warm pass goes through the normal
    read-through cache without forcing, so an unchanged project costs one
    SELECT. Cost tracks actual data churn, not project count.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("finance warm tick skipped: no DB pool")
            return
        from v2.services import finance_warm
        stats = await finance_warm.warm_all(pool)
        _ml_log.info("finance warm tick: %s", stats)
    except Exception as err:  # noqa: BLE001
        _ml_log.warning("finance warm tick failed: %s", err)


async def _sync_ml_notices_job() -> None:
    """Pull /communications/notices for every user with a live ML token,
    upsert into Railway Postgres ml_notices, dispatch new ones to Telegram."""
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("ML notices tick skipped: no DB pool")
            return
        result = await ml_notices_svc.sync_all_users_notices(pool)
        _ml_log.info(
            "ML notices tick: users=%s fetched=%s saved=%s tg_sent=%s",
            result.get("users"), result.get("fetched"),
            result.get("saved"), result.get("sent"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("ML notices job failed: %s", err)


async def _backfill_all_users_job() -> None:
    """Daily catch-up: pull last 24h from orders/questions/claims/items/messages
    for every ML-connected user. Closes gaps if webhook delivery failed."""
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("ML backfill tick skipped: no DB pool")
            return
        result = await ml_backfill_svc.backfill_all_users(pool, days=1)
        _ml_log.info(
            "ML backfill tick: users=%s fetched=%s saved=%s",
            result.get("users"), result.get("fetched"), result.get("saved"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("ML backfill job failed: %s", err)


async def _fbm_capacity_check_job() -> None:
    """Scrape FBM space-purchase page, detect when ML opens new units in
    «Pequenos» / «Grandes» categories. Push TG alert on transition 0→N>0."""
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("FBM capacity job skipped: no DB pool")
            return
        from v2.services import ml_fbm_capacity as _cap
        res = await _cap.check_all_users(pool)
        _ml_log.info(
            "FBM capacity tick: users=%s alerts=%s errors=%s",
            res.get("users_checked"), res.get("alerts"), res.get("errors"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("FBM capacity job failed: %s", err)


async def _aging_stock_alerts_job() -> None:
    """Scan ml_full_inventory + velocity for not_supported/lost/transfer units
    and «excedente» (slow movers) — push TG notices via ml_notices."""
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("aging alerts job skipped: no DB pool")
            return
        from v2.services import ml_aging_alerts as _aging
        totals = await _aging.scan_all_users(pool)
        _ml_log.info(
            "Aging stock alerts tick: users=%s not_supported=%s lost=%s "
            "transfer=%s excedente=%s skipped_dedup=%s",
            totals.get("users"), totals.get("not_supported"),
            totals.get("lost"), totals.get("transfer"),
            totals.get("excedente"), totals.get("skipped_dedup"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("aging alerts job failed: %s", err)


async def _full_inventory_refresh_job() -> None:
    """Refresh physical Full warehouse stock for every ML-connected user.
    Runs on cron (4h) — stock в Full меняется быстро при активных продажах,
    чтобы цифра в TG совпадала с ML UI нужна частая синхронизация."""
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("full_inventory job skipped: no DB pool")
            return
        from v2.services import ml_full_inventory as _full_inv
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT user_id FROM ml_user_tokens WHERE access_token IS NOT NULL"
            )
        total_inv = 0
        total_failed = 0
        for r in rows:
            uid = r["user_id"]
            try:
                res = await _full_inv.refresh_user_full_inventory(pool, uid)
                total_inv += res.get("inventories", 0)
                total_failed += res.get("failed", 0)
            except Exception as err:  # noqa: BLE001
                _ml_log.warning("full_inventory tick user %s: %s", uid, err)
        _ml_log.info(
            "ML full_inventory tick: users=%s inventories=%s failed=%s",
            len(rows), total_inv, total_failed,
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("ML full_inventory job failed: %s", err)


async def _backfill_startup_kickoff() -> None:
    """Run on service startup with days=7 — catches up gaps from long downtime
    (scheduler stalls, deployment failures, etc). The 24h cron only does days=1
    so if backfill missed multiple days, normal cron would never recover them.
    Inспирировано инцидентом 2026-05-13 где ml_user_orders простоял 7 дней.

    Делает ДВА catch-up'а:
    1. ml_backfill.backfill_all_users(days=7) → пишет в ml_notices (события
       для TG-dispatch'а и финрепортов).
    2. ml_orders.refresh_for_period(days_back=7) → пишет в ml_user_orders
       (canonical orders cache, который читает inventory_forecast для
       sold_in_window / avg_daily / days_left). Без этого stock в TG не
       совпадает с реальностью на ML side даже после нашего фикса.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("startup backfill kickoff skipped: no DB pool")
            return
        # (1) notices/events backfill
        result = await ml_backfill_svc.backfill_all_users(pool, days=7)
        _ml_log.info(
            "startup backfill kickoff (days=7): users=%s fetched=%s saved=%s",
            result.get("users"), result.get("fetched"), result.get("saved"),
        )
        # (2) canonical orders cache refresh (per-user, paginated)
        from v2.services import ml_orders as _ml_orders_kick
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT user_id FROM ml_user_tokens WHERE access_token IS NOT NULL"
            )
        for r in rows:
            uid = r["user_id"]
            try:
                res = await _ml_orders_kick.refresh_for_period(pool, uid, days_back=7)
                _ml_log.info(
                    "startup orders cache user=%s fetched=%s saved=%s pages=%s",
                    uid, res.get("fetched"), res.get("saved"), res.get("pages"),
                )
            except Exception as err:  # noqa: BLE001
                _ml_log.warning("startup orders cache user=%s failed: %s", uid, err)
        # (3) ml_full_inventory — physical Full warehouse stock per inventory_id.
        # Replaces user XLSX uploads — ml_inventory_forecast._get_stock читает
        # это priority-1 чтобы сток в TG совпадал с ML UI («Aptas para venda»).
        from v2.services import ml_full_inventory as _full_inv_kick
        for r in rows:
            uid = r["user_id"]
            try:
                res = await _full_inv_kick.refresh_user_full_inventory(pool, uid)
                _ml_log.info(
                    "startup full inventory user=%s: inventories=%s mlbs=%s failed=%s",
                    uid, res.get("inventories"), res.get("mlbs"), res.get("failed"),
                )
            except Exception as err:  # noqa: BLE001
                _ml_log.warning("startup full inventory user=%s failed: %s", uid, err)
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("startup backfill kickoff failed: %s", err)


async def _promo_analytics_finalize_job() -> None:
    """Daily 06:00 UTC = 03:00 BRT — finalize promotion outcome windows
    older than 14d (compute treatment_revenue + delta vs baseline)."""
    try:
        from v2.services import ml_promo_analytics as analytics
        pool = await get_pool()
        if pool is None:
            return
        result = await analytics.finalize_due_outcomes(pool)
        _ml_log.info(
            "promo analytics finalize tick: considered=%s finalized=%s",
            result.get("considered"), result.get("finalized"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("promo analytics finalize job failed: %s", err)


async def _ai_usage_admin_summary_job() -> None:
    """Daily 22:00 UTC = 19:00 BRT — fires admin TG alert with last 24h
    OpenRouter spend (calls + tokens + R$). Helps catch runaway costs
    early (Sonnet vision на photo descriptions может неожиданно вырасти)."""
    try:
        from v2.services import ai_usage_tracker as tracker
        pool = await get_pool()
        if pool is None:
            return
        await tracker.dispatch_daily_admin_summary(pool)
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("ai_usage admin summary job failed: %s", err)


async def _reconciliation_job() -> None:
    """Weekly Monday 14 UTC = 11 BRT — compare fatura ML vs bank_tx и
    Full Express CSV vs bank_tx за last completed month + current MTD.
    Если расхождение > R$50 → admin TG alert per project per source.
    Idempotent через reconciliation_alert_log (per project/month/source)."""
    try:
        from v2.services import ml_reconciliation_alerts as recon_svc
        pool = await get_pool()
        if pool is None:
            return
        result = await recon_svc.reconcile_all_users(pool)
        _ml_log.info(
            "reconciliation tick: users=%s alerts=%s",
            result.get("users"), result.get("alerts"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("reconciliation job failed: %s", err)


async def _ads_summary_job() -> None:
    """Weekly Monday 11:00 UTC = 08:00 BRT — ads recap card per campaign
    (top 10 by revenue, last 14d): spent / sold / revenue / ROAS / ROMI
    + deep-link на ML Ads UI."""
    try:
        from v2.services import ml_ads_summary as ads_svc
        pool = await get_pool()
        if pool is None:
            return
        result = await ads_svc.dispatch_all_users(pool)
        _ml_log.info(
            "ads summary tick: users=%s campaigns=%s sent=%s",
            result.get("users"), result.get("campaigns"), result.get("sent"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("ads summary job failed: %s", err)


async def _retirada_alerts_job() -> None:
    """Daily Retirada Full alerts. New rows from Relatorio_Tarifas_Full_*.xlsx
    (Descarte = critical, Envio para o endereço = informational) trigger
    a one-shot TG alert per user per `Nº do custo`. 13:30 UTC = 10:30 BRT."""
    try:
        from v2.services import ml_retirada_alerts as retirada_svc
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("retirada alerts tick skipped: no DB pool")
            return
        result = await retirada_svc.dispatch_retirada_alerts_all_users(pool)
        _ml_log.info(
            "retirada alerts tick: users=%s checked=%s sent=%s skipped=%s",
            result.get("users"), result.get("checked"),
            result.get("sent"), result.get("skipped"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("retirada alerts job failed: %s", err)


async def _mark_stale_drafts_job() -> None:
    """Daily housekeeping for nf_publishing_drafts.

    1. status='draft' AND updated_at < NOW() − 30d → status='abandoned'
    2. status='abandoned' AND updated_at < NOW() − 90d → hard-deleted

    Cheap (two UPDATE/DELETE statements), runs at 02:00 UTC to avoid peak
    traffic. Idempotent — safe to invoke manually from a REPL for tests.
    """
    try:
        from v2.services import nf_drafts as nf_drafts_svc
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("stale-drafts cleanup skipped: no DB pool")
            return
        result = await nf_drafts_svc.cleanup_stale(pool)
        _ml_log.info(
            "stale-drafts cleanup: abandoned=%s deleted=%s",
            result.get("abandoned"), result.get("deleted"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("stale-drafts job failed: %s", err)


async def _photo_descriptions_auto_gen_job() -> None:
    """Daily auto-generate AI photo descriptions for items without them.
    Picks top-15 most-sold active items per user, throttles 4s per item.
    Cost cap ≈ $1/user/day at $0.06 per item batch."""
    try:
        from v2.services import ml_photo_descriptions as photo_svc
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("photo-desc auto-gen tick skipped: no DB pool")
            return
        result = await photo_svc.auto_generate_all_users(pool)
        _ml_log.info(
            "photo-desc auto-gen: users=%s items=%s desc=%s errors=%s",
            result.get("users"), result.get("items_processed"),
            result.get("descriptions_generated"), result.get("errors"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("photo-desc auto-gen job failed: %s", err)


async def _inventory_alerts_job() -> None:
    """Daily inventory critical-stock alerts. For each user with TG settings
    iterate active items, send alert (1 per item per 7 days dedup) if
    days_left < 7. Runs at 12 UTC = 09 BRT — morning seller checks TG."""
    try:
        from v2.services import ml_inventory_forecast as inv_svc
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("inventory alerts tick skipped: no DB pool")
            return
        result = await inv_svc.dispatch_inventory_alerts_all_users(pool)
        _ml_log.info(
            "inventory alerts tick: users=%s checked=%s sent=%s skipped=%s",
            result.get("users"), result.get("checked"),
            result.get("sent"), result.get("skipped"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("inventory alerts job failed: %s", err)


async def _dispatch_pending_telegram_job() -> None:
    """Drain Telegram queue for every user with pending notices.

    Independent of /communications/notices fetch (which runs every 5 min) —
    webhook writes orders/questions/claims/items in real time, this cron just
    empties the outbox without burning ML quota. Runs every 2 min so end-to-end
    latency from "ML event" → "TG message" is at most ~2 min, regardless of
    whether the user has the site open.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("TG dispatch tick skipped: no DB pool")
            return
        result = await ml_notices_svc.dispatch_all_pending(pool)
        _ml_log.info(
            "TG dispatch tick: users=%s sent=%s",
            result.get("users"), result.get("sent"),
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("TG dispatch job failed: %s", err)


async def _refresh_promotions_job() -> None:
    """Scan ML promo offers per user every 30 min. New `candidate` offers
    get pushed to ml_notices (topic='promotions') so the existing TG dispatch
    cron emits Aceitar/Rejeitar inline buttons.

    This is independent of the seller opening any UI — server-driven.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("Promotions refresh tick skipped: no DB pool")
            return
        await ml_user_promotions_svc.ensure_schema(pool)
        # Ensure margin cache table exists — dispatch_pending_candidates
        # reads from it without compute_pnl (cache miss = "calculando" hint).
        from v2.services import ml_item_margin as _margin_svc
        await _margin_svc.ensure_schema(pool)
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT user_id FROM ml_user_tokens WHERE access_token IS NOT NULL"
            )
        user_ids = [r["user_id"] for r in rows]
        # Lowered from 15 → 4 per tick: при 30-min interval это max 4 промо
        # каждые полчаса, ~192/день. User feedback: "акции приходят кучей в
        # один момент" — 15 был слишком жадный, при типичном ML refresh
        # все 15 уезжали за один TG-tick (1 min). Spread держит ленту читабельной.
        dispatch_limit = int(os.environ.get("PROMOTIONS_DISPATCH_LIMIT_PER_TICK", "4"))
        reminder_hours = float(os.environ.get("PROMOTIONS_REMINDER_HOURS", "24"))
        # Honour user alert preferences from onboarding wizard. Users who
        # explicitly disabled `promocoes` still get their cache refreshed
        # (so the in-app /escalar/promotions page is fresh) but no TG push.
        from v2.services import onboarding as _onboarding_svc
        await _onboarding_svc.ensure_schema(pool)
        prefs_map = await _onboarding_svc.get_alert_prefs_for_users(pool, user_ids)
        total_first = 0
        total_reminder = 0
        skipped_dispatch = 0
        for uid in user_ids:
            try:
                await ml_user_promotions_svc.refresh_user_promotions(pool, uid)
            except Exception as err:  # noqa: BLE001
                _ml_log.exception("promotions refresh user %s failed: %s", uid, err)
                continue
            user_prefs = prefs_map.get(uid)
            if user_prefs is not None and user_prefs.get("promocoes") is False:
                skipped_dispatch += 1
                continue
            try:
                disp = await ml_user_promotions_svc.dispatch_pending_candidates(
                    pool, uid,
                    normalize_event=ml_normalize_svc.normalize_event,
                    upsert_notice=ml_notices_svc.upsert_normalized,
                    limit=dispatch_limit,
                    reminder_hours=reminder_hours,
                )
                total_first += disp.get("sent_first", 0)
                total_reminder += disp.get("sent_reminder", 0)
            except Exception as err:  # noqa: BLE001
                _ml_log.exception(
                    "promotions dispatch user %s failed: %s", uid, err,
                )
            await _asyncio.sleep(0.3)
        _ml_log.info(
            "Promotions refresh tick: users=%s sent_first=%s sent_reminder=%s skipped_pref=%s",
            len(user_ids), total_first, total_reminder, skipped_dispatch,
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("Promotions refresh job failed: %s", err)


async def _daily_kpi_snapshot_job() -> None:
    """Snapshot per-item KPIs daily into listing_kpi_daily — the canonical
    time-series for trend / anomaly / journey analysis.

    Sources:
      - Visits 30d total per item (from ml_visits cache)
      - Sales last 30d per item (from vendas)
      - Available quantity (from ml_user_items)

    Runs once per day. Also diffs ml_item_context vs the latest changelog
    entries to auto-log price/photo/title changes.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("Daily KPI snapshot skipped: no DB pool")
            return
        from v2.services import (
            listing_journey as _journey_svc,
            ml_visits as _visits_svc,
            ml_user_items as _items_svc,
        )
        from v2.parsers import db_loader as _db_loader
        from v2.settings import get_settings as _get_settings
        from datetime import datetime as _dt, timedelta as _td

        await _journey_svc.ensure_schema(pool)
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT user_id FROM ml_user_tokens WHERE access_token IS NOT NULL"
            )
        user_ids = [r["user_id"] for r in rows]
        total_kpi_rows = 0
        total_change_events = 0
        for uid in user_ids:
            try:
                # Visits per item — sum across 30d window from cache
                async with pool.acquire() as conn:
                    visit_rows = await conn.fetch(
                        "SELECT item_id, visits_30d FROM ml_item_visits WHERE user_id = $1",
                        uid,
                    )
                visits_by_item = {r["item_id"]: int(r["visits_30d"] or 0) for r in visit_rows}

                # Sales / units / revenue last 30d per item from vendas
                units_by_item: dict[str, int] = {}
                revenue_by_item: dict[str, float] = {}
                if _get_settings().storage_mode == "db":
                    vendas_rows = await _db_loader.load_user_vendas(pool, uid)
                    cutoff = _dt.utcnow() - _td(days=30)
                    for row in vendas_rows:
                        sale_dt = getattr(row, "date", None) or getattr(row, "sale_date", None)
                        if isinstance(sale_dt, _dt) and sale_dt < cutoff:
                            continue
                        mlb = (getattr(row, "mlb", None) or "").strip()
                        if not mlb:
                            continue
                        units_by_item[mlb] = units_by_item.get(mlb, 0) + int(getattr(row, "units", 1) or 1)
                        rev = float(getattr(row, "revenue", 0) or 0)
                        revenue_by_item[mlb] = revenue_by_item.get(mlb, 0.0) + rev

                # Available qty from ml_user_items
                async with pool.acquire() as conn:
                    qty_rows = await conn.fetch(
                        "SELECT item_id, available_quantity FROM ml_user_items WHERE user_id = $1",
                        uid,
                    )
                qty_by_item = {r["item_id"]: int(r["available_quantity"] or 0) for r in qty_rows}

                saved = await _journey_svc.snapshot_today(
                    pool, uid,
                    visits_by_item=visits_by_item,
                    units_by_item=units_by_item,
                    revenue_by_item=revenue_by_item,
                    available_qty_by_item=qty_by_item,
                )
                total_kpi_rows += saved

                # Auto-detect changes (price/photos/title)
                ch = await _journey_svc.detect_context_changes(pool, uid)
                total_change_events += ch.get("events_logged", 0)
            except Exception as err:  # noqa: BLE001
                _ml_log.exception("Daily KPI snapshot user %s failed: %s", uid, err)
            await _asyncio.sleep(0.5)
        _ml_log.info(
            "Daily KPI snapshot: users=%s kpi_rows=%s change_events=%s",
            len(user_ids), total_kpi_rows, total_change_events,
        )
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("Daily KPI snapshot job failed: %s", err)


async def _nightly_refresh_all_users_job() -> None:
    """03:00 UTC = 00:00 BRT. Refresh every ML cache for every connected user
    so the morning's first dashboard load reads from DB instantly instead of
    waiting for ml_quality + ml_visits + ml_account_health refreshes (which
    can total 30-60s for a seller with 100+ items).

    Heavy job — runs once a day. Per-user budget: ~30s + ML rate-limit sleeps.
    """
    try:
        pool = await get_pool()
        if pool is None:
            _ml_log.warning("Nightly refresh skipped: no DB pool")
            return
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT user_id FROM ml_user_tokens WHERE access_token IS NOT NULL"
            )
        user_ids = [r["user_id"] for r in rows]
        if not user_ids:
            return
        # Make sure all schemas exist (cheap, idempotent).
        await ml_account_health_svc.ensure_schema(pool)
        await ml_user_items_svc.ensure_schema(pool)
        await ml_quality_svc.ensure_schema(pool)
        await ml_visits_svc.ensure_schema(pool)
        await ml_user_questions_svc.ensure_schema(pool)
        await ml_user_claims_svc.ensure_schema(pool)
        await ml_user_promotions_svc.ensure_schema(pool)

        for uid in user_ids:
            try:
                await ml_account_health_svc.refresh_user_health(pool, uid)
            except Exception as err:  # noqa: BLE001
                _ml_log.warning("nightly health user %s: %s", uid, err)
            try:
                await ml_user_items_svc.refresh_user_items(pool, uid, status="active")
            except Exception as err:  # noqa: BLE001
                _ml_log.warning("nightly items user %s: %s", uid, err)
            # Pull paused/closed/under_review too so the questions UI can split
            # them into "active vs archive" and TG dispatch can skip
            # un-answerable ones (ML returns 400 not_active_item otherwise).
            for _inactive in ("paused", "closed", "under_review"):
                try:
                    await ml_user_items_svc.refresh_user_items(pool, uid, status=_inactive)
                except Exception as err:  # noqa: BLE001
                    _ml_log.warning("nightly items %s user %s: %s", _inactive, uid, err)
            # Get item ids for downstream caches.
            try:
                async with pool.acquire() as conn:
                    item_rows = await conn.fetch(
                        "SELECT item_id FROM ml_user_items WHERE user_id = $1 AND status = 'active'",
                        uid,
                    )
                ids = [r["item_id"] for r in item_rows]
            except Exception as err:  # noqa: BLE001
                _ml_log.warning("nightly items list user %s: %s", uid, err)
                ids = []
            if ids:
                try:
                    await ml_quality_svc.refresh_user_quality(pool, uid, ids, limit=500)
                except Exception as err:  # noqa: BLE001
                    _ml_log.warning("nightly quality user %s: %s", uid, err)
                try:
                    await ml_visits_svc.refresh_user_visits(pool, uid, ids, limit=500)
                except Exception as err:  # noqa: BLE001
                    _ml_log.warning("nightly visits user %s: %s", uid, err)
                try:
                    await ml_user_promotions_svc.refresh_user_promotions(
                        pool, uid, item_ids=ids,
                    )
                except Exception as err:  # noqa: BLE001
                    _ml_log.warning("nightly promotions user %s: %s", uid, err)
                # Physical Full warehouse stock — replaces user XLSX uploads.
                # ml_full_inventory cache читается inventory_forecast'ом
                # priority-1 (см. ml_inventory_forecast._get_stock).
                try:
                    from v2.services import ml_full_inventory as _full_inv_svc
                    res = await _full_inv_svc.refresh_user_full_inventory(pool, uid)
                    _ml_log.info(
                        "nightly full inventory user=%s: inventories=%s mlbs=%s failed=%s",
                        uid, res.get("inventories"), res.get("mlbs"), res.get("failed"),
                    )
                except Exception as err:  # noqa: BLE001
                    _ml_log.warning("nightly full_inventory user %s: %s", uid, err)
            try:
                await ml_user_questions_svc.refresh_user_questions(pool, uid)
            except Exception as err:  # noqa: BLE001
                _ml_log.warning("nightly questions user %s: %s", uid, err)
            try:
                await ml_user_claims_svc.refresh_user_claims(pool, uid)
            except Exception as err:  # noqa: BLE001
                _ml_log.warning("nightly claims user %s: %s", uid, err)
            try:
                from v2.services import ml_item_margin as _margin_svc
                await _margin_svc.ensure_schema(pool)
                _mres = await _margin_svc.refresh_user_item_margins(pool, uid, period_months=3)
                _ml_log.info(
                    "nightly margin user=%s computed=%s items=%s projects=%s",
                    uid, _mres.get("computed"), _mres.get("items_total"),
                    _mres.get("projects"),
                )
            except Exception as err:  # noqa: BLE001
                _ml_log.warning("nightly margin user %s: %s", uid, err)
            await _asyncio.sleep(1.0)
        _ml_log.info("Nightly refresh tick complete: users=%s", len(user_ids))
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("Nightly refresh job failed: %s", err)


@app.on_event("startup")
async def _v2_startup() -> None:
    global _ml_scheduler
    pool = await create_pool()

    # Ensure ML OAuth tables exist on boot (idempotent).
    if pool is not None:
        try:
            await ml_oauth_svc.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("ML OAuth schema bootstrap failed: %s", err)
        try:
            await positions_storage.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("Positions schema bootstrap failed: %s", err)
        try:
            await ml_notices_svc.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("ML notices schema bootstrap failed: %s", err)
        try:
            await ml_item_context_svc.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("ML item context schema bootstrap failed: %s", err)
        try:
            await ml_claims_dispatch_svc.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("ML claims dispatch schema bootstrap failed: %s", err)
        try:
            await ml_messages_dispatch_svc.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("ML messages dispatch schema bootstrap failed: %s", err)
        try:
            # Was missing — production tables ml_ad_campaigns / ml_ad_ads
            # were created by an older revision and never picked up the
            # `product_id` column from later migrations. Result was a
            # 500 UndefinedColumnError every time someone hit /ads/campaigns.
            from v2.storage import ads_storage as _ads_storage
            await _ads_storage.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("ads_storage schema bootstrap failed: %s", err)
        try:
            from v2.services import ml_orders as _ml_orders_svc
            await _ml_orders_svc.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("ml_orders schema bootstrap failed: %s", err)
        try:
            await ml_anomalies_svc.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("ml_anomalies schema bootstrap failed: %s", err)
        try:
            from v2.services import goals as _goals_svc
            await _goals_svc.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("goals schema bootstrap failed: %s", err)
        try:
            from v2.services import project_members as _project_members_svc
            await _project_members_svc.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("project_members schema bootstrap failed: %s", err)
        try:
            from v2.services import bank_balances as _bank_balances_svc
            await _bank_balances_svc.ensure_schema(pool)
        except Exception as err:  # noqa: BLE001
            _ml_log.exception("bank_balances schema bootstrap failed: %s", err)

    # Spin up the headless Chromium used by /escalar/positions scraper.
    # Failure here is logged but non-fatal — the scraper self-heals on first use.
    try:
        await ml_scraper.init()
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("ml_scraper init failed: %s", err)
    try:
        await ml_scraper_chat.init()
    except Exception as err:  # noqa: BLE001
        _ml_log.exception("ml_scraper_chat init failed: %s", err)

    # Everything below acts on live sellers — Telegram pushes, ML token
    # refresh, price reverts. A local copy pointed at the production DB sets
    # SCHEDULER_ENABLED=0 so it doesn't run them a second time; production
    # leaves it unset.
    if os.environ.get("SCHEDULER_ENABLED", "1") in ("0", "false", "False"):
        _ml_log.warning("Scheduler disabled (SCHEDULER_ENABLED=0): no cron jobs, no boot kicks")
        return

    # Start APScheduler for periodic token refresh.
    _ml_scheduler = AsyncIOScheduler()
    _ml_scheduler.add_job(
        _refresh_ml_tokens_job,
        "interval",
        hours=5,
        id="ml_token_refresh",
        replace_existing=True,
    )
    # Finance cache warm-up. Default 03:20 UTC = ~00:20 in São Paulo: after the
    # day's uploads, before anyone opens the dashboard. `max_instances=1` +
    # `coalesce` matter here more than elsewhere — a pass can run for minutes,
    # and overlapping passes would compete for the single worker.
    _warm_hour = int(os.environ.get("FINANCE_WARM_HOUR", "3"))
    _warm_minute = int(os.environ.get("FINANCE_WARM_MINUTE", "20"))
    if os.environ.get("FINANCE_WARM_ENABLED", "1") not in ("0", "false", "False"):
        _ml_scheduler.add_job(
            _warm_finance_cache_job,
            CronTrigger(hour=_warm_hour, minute=_warm_minute, timezone="UTC"),
            id="finance_cache_warm",
            max_instances=1,
            coalesce=True,
            replace_existing=True,
        )
    # /communications/notices sync (Phase 1 — ML anouncements: billing, policies).
    # Usually empty for most sellers. Runs slowly as it's a secondary source.
    # ML «communications/notices» + Telegram. Default 5m matches product expectation;
    # set NOTICES_SYNC_INTERVAL_MIN=1440 (etc.) on Railway if you need less API traffic.
    _notices_interval = int(os.environ.get("NOTICES_SYNC_INTERVAL_MIN", "5"))
    _ml_scheduler.add_job(
        _sync_ml_notices_job,
        "interval",
        minutes=_notices_interval,
        id="ml_notices_sync",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Dispatch-only cron — drains TG queue every 2 min regardless of fetch
    # status. Webhook writes notices in real time, this empties the outbox so
    # the user gets pings within 2 min without any UI interaction.
    _dispatch_interval = int(os.environ.get("TG_DISPATCH_INTERVAL_MIN", "2"))
    _ml_scheduler.add_job(
        _dispatch_pending_telegram_job,
        "interval",
        minutes=_dispatch_interval,
        id="tg_dispatch_pending",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Questions auto-dispatch to Telegram with AI suggestion + inline buttons.
    # Default 5 min — gives seller near-realtime alerts on new buyer questions.
    _qa_interval = int(os.environ.get("QUESTIONS_TG_INTERVAL_MIN", "5"))
    _ml_scheduler.add_job(
        _dispatch_questions_to_tg_job,
        "interval",
        minutes=_qa_interval,
        id="questions_tg_dispatch",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Claims auto-dispatch to Telegram for actionable opened claims (no
    # return record yet, or return parcel arrived back at seller). Default
    # 5 min. Reads ml_user_claims directly — does not depend on the legacy
    # ml_notices path.
    _claims_interval = int(os.environ.get("CLAIMS_TG_INTERVAL_MIN", "5"))
    _ml_scheduler.add_job(
        _dispatch_claims_to_tg_job,
        "interval",
        minutes=_claims_interval,
        id="claims_tg_dispatch",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Price-revert verification — catches the silent case where ML's PUT
    # /items returned 200 OK but pricing-automation rewrote the price
    # back minutes later. Scans escalar_audit for unverified
    # price_raised/price_lowered events between 5 and 60 min old, GETs
    # the current price, alerts seller if diverged > 1%.
    _price_revert_interval = int(os.environ.get("PRICE_REVERT_CHECK_INTERVAL_MIN", "5"))
    _ml_scheduler.add_job(
        _price_revert_check_job,
        "interval",
        minutes=_price_revert_interval,
        id="price_revert_check",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Messages auto-dispatch to Telegram for new buyer order-messages.
    # Default 5 min. Reads ml_notices(topic='messages') directly — webhook
    # is the only data source since ML's public messaging API is restricted.
    _msg_interval = int(os.environ.get("MESSAGES_TG_INTERVAL_MIN", "5"))
    _ml_scheduler.add_job(
        _dispatch_messages_to_tg_job,
        "interval",
        minutes=_msg_interval,
        id="messages_tg_dispatch",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Daily sales summary — fires at 23:00 UTC = 20:00 BRT (end-of-day for
    # Brazilian sellers). Aggregates yesterday's vendas/visits/ads caches
    # already populated by other jobs and ships the recap to each seller's
    # Telegram. Hour env-tunable for ops (test runs / different markets).
    _summary_hour = int(os.environ.get("DAILY_SUMMARY_TG_HOUR_UTC", "23"))
    _summary_minute = int(os.environ.get("DAILY_SUMMARY_TG_MINUTE_UTC", "0"))
    _ml_scheduler.add_job(
        _dispatch_daily_sales_summary_job,
        CronTrigger(hour=_summary_hour, minute=_summary_minute, timezone="UTC"),
        id="daily_sales_summary_tg",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Positions refresh cron removed 2026-10-04: the ML account behind the
    # scraper is dead, so the daily walk only produced failed requests and a
    # "session expired" Telegram alert. The service and its endpoints are
    # still in the tree; nothing schedules them any more.

    # Anomalies dispatch — fires 30 minutes after daily-summary so the
    # seller sees the recap first, then the anomaly follow-up.
    _anomalies_hour = int(os.environ.get("ANOMALIES_TG_HOUR_UTC", "23"))
    _anomalies_minute = int(os.environ.get("ANOMALIES_TG_MINUTE_UTC", "30"))
    _ml_scheduler.add_job(
        _dispatch_anomalies_job,
        CronTrigger(hour=_anomalies_hour, minute=_anomalies_minute, timezone="UTC"),
        id="anomalies_tg",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Photo A/B test result dispatch — every hour, picks up experiments
    # whose ends_at has elapsed and ships the treatment-vs-baseline diff.
    _photo_ab_interval = int(os.environ.get("PHOTO_AB_INTERVAL_MIN", "60"))
    _ml_scheduler.add_job(
        _dispatch_photo_ab_results_job,
        "interval",
        minutes=_photo_ab_interval,
        id="photo_ab_results_tg",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Daily backfill from orders/questions/claims/items/messages (Phase 2 — catch-up
    # for webhook gaps). Webhook is the primary real-time source; this is the safety net.
    _backfill_interval_hours = float(os.environ.get("BACKFILL_INTERVAL_HOURS", "24"))
    _ml_scheduler.add_job(
        _backfill_all_users_job,
        "interval",
        hours=_backfill_interval_hours,
        id="ml_backfill_daily",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Physical Full warehouse stock sync every 4h — ml_inventory_forecast reads
    # this priority-1 (over XLSX upload + /items.available_quantity). Default
    # 4h to keep TG stock numbers within ~percent of live ML UI; override via
    # FULL_INVENTORY_INTERVAL_HOURS.
    _full_inv_interval = float(os.environ.get("FULL_INVENTORY_INTERVAL_HOURS", "4"))
    _ml_scheduler.add_job(
        _full_inventory_refresh_job,
        "interval",
        hours=_full_inv_interval,
        id="ml_full_inventory_refresh",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Aging stock alerts — daily at 11:00 UTC = 08:00 BRT. Scans Full
    # inventory for not_supported/lost/transfer units and slow-movers
    # (excedente > 60d at current velocity). 7-day dedup per item-type
    # avoids floor flood. ML doesn't expose exact discard deadlines via
    # API — alerts give heads-up + deep-link to ML space management UI.
    _ml_scheduler.add_job(
        _aging_stock_alerts_job,
        CronTrigger(hour=11, minute=0, timezone="UTC"),
        id="ml_aging_stock_alerts_daily",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # FBM space-purchase capacity check — every 2h. Scrapes ML's web-UI page
    # «Comprar mais espaço no Full» (public API doesn't expose this) via
    # the existing Playwright session. Alerts on transition 0→N>0 для каждой
    # категории (Pequenos / Grandes) — momento когда ML открывает slots.
    # Auto-buy НЕ делаем — финансовое действие требует explicit user click.
    _fbm_cap_interval = float(os.environ.get("FBM_CAPACITY_CHECK_INTERVAL_H", "2"))
    _ml_scheduler.add_job(
        _fbm_capacity_check_job,
        "interval",
        hours=_fbm_cap_interval,
        id="ml_fbm_capacity_check",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Promotions discovery — sweep ML for new offers per user, push new
    # candidates to ml_notices for TG dispatch. 30-min default. Independent
    # of seller opening UI — purely server-driven.
    _promo_interval = int(os.environ.get("PROMOTIONS_REFRESH_INTERVAL_MIN", "30"))
    _ml_scheduler.add_job(
        _refresh_promotions_job,
        "interval",
        minutes=_promo_interval,
        id="ml_promotions_refresh",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Nightly refresh — at 03:00 UTC (= 00:00 BRT), pre-warm every cache for
    # every connected user so the morning's first dashboard load reads from
    # DB instantly. Heavy but runs once a day.
    _ml_scheduler.add_job(
        _nightly_refresh_all_users_job,
        CronTrigger(hour=3, minute=0, timezone="UTC"),
        id="nightly_refresh_all_caches",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Daily KPI snapshot at 04:00 UTC — runs after nightly refresh so caches
    # are warm. Populates listing_kpi_daily for trend / anomaly / journey.
    _ml_scheduler.add_job(
        _daily_kpi_snapshot_job,
        CronTrigger(hour=4, minute=0, timezone="UTC"),
        id="listing_kpi_daily_snapshot",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Inventory critical-stock alerts at 12:00 UTC = 09:00 BRT — morning
    # window when sellers actually check TG. Per-item dedup 7 days so the
    # same item can't repeat-alert daily while seller waits for restock.
    _ml_scheduler.add_job(
        _inventory_alerts_job,
        CronTrigger(hour=12, minute=0, timezone="UTC"),
        id="inventory_alerts_daily",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Promo analytics finalize at 06:00 UTC = 03:00 BRT — closes 14d
    # post-accept observation windows for accepted promotions, computes
    # treatment_revenue and delta vs baseline.
    _ml_scheduler.add_job(
        _promo_analytics_finalize_job,
        CronTrigger(hour=6, minute=0, timezone="UTC"),
        id="promo_analytics_finalize_daily",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # AI usage admin summary at 22:00 UTC = 19:00 BRT — last 24h spend
    # totals/by-service to super-admin TG. One row in admin chat per day.
    _ml_scheduler.add_job(
        _ai_usage_admin_summary_job,
        CronTrigger(hour=22, minute=0, timezone="UTC"),
        id="ai_usage_admin_summary_daily",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Retirada Full alerts at 13:30 UTC = 10:30 BRT — после inventory_alerts
    # (12:00). По Relatorio_Tarifas_Full_*.xlsx находит Descarte/Envio rows
    # которые seller ещё не видел. Per-row dedup forever.
    _ml_scheduler.add_job(
        _retirada_alerts_job,
        CronTrigger(hour=13, minute=30, timezone="UTC"),
        id="retirada_alerts_daily",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # NF-publishing drafts housekeeping at 02:00 UTC. Abandons stale drafts
    # (>30 days untouched) and hard-deletes long-abandoned rows (>90 days).
    _ml_scheduler.add_job(
        _mark_stale_drafts_job,
        CronTrigger(hour=2, minute=0, timezone="UTC"),
        id="nf_drafts_stale_cleanup_daily",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Weekly reconciliation — Monday 14:00 UTC = 11:00 BRT. Detects
    # mismatches: fatura ML totals vs bank_tx[mercadolivre] и Full Express
    # CSV vs bank_tx[fulfillment]. Alert admin TG если delta > R$50.
    _ml_scheduler.add_job(
        _reconciliation_job,
        CronTrigger(day_of_week="mon", hour=14, minute=0, timezone="UTC"),
        id="reconciliation_weekly",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Weekly ads recap — Monday 11:00 UTC = 08:00 BRT. Per-campaign card
    # с 14d метриками + кнопка-deeplink на ML Ads UI. (Phase 2 после ML
    # Ads PUT API docs — добавлю budget/ROAS controls inline.)
    _ml_scheduler.add_job(
        _ads_summary_job,
        CronTrigger(day_of_week="mon", hour=11, minute=0, timezone="UTC"),
        id="ads_summary_weekly",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Photo-description auto-generation at 05:00 UTC — runs after nightly
    # ml_user_items refresh (03:00) so popular new items get described
    # without seller manually triggering. Caps at 15 items/user/day to
    # control OpenRouter spend (~$1/user/day worst case).
    _ml_scheduler.add_job(
        _photo_descriptions_auto_gen_job,
        CronTrigger(hour=5, minute=0, timezone="UTC"),
        id="photo_descriptions_auto_gen_daily",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    # Attach stall-detection listener BEFORE start so we don't miss the very
    # first burst of skips. See _on_scheduler_event docstring.
    _ml_scheduler.add_listener(
        _on_scheduler_event,
        EVENT_JOB_MAX_INSTANCES | EVENT_JOB_EXECUTED | EVENT_JOB_ERROR,
    )
    _ml_scheduler.start()
    _ml_log.info(
        "ML schedulers started: token_refresh=5h, notices_sync=%dm, "
        "tg_dispatch=%dm, backfill=%.2fh, promotions_refresh=%dm, "
        "nightly_refresh=03:00 UTC",
        _notices_interval, _dispatch_interval, _backfill_interval_hours,
        _promo_interval,
    )

    # Kick once on boot so tokens that expired during downtime get refreshed immediately.
    _asyncio.create_task(_refresh_ml_tokens_job())
    # Also kick notices sync — catches anything missed while API was down.
    _asyncio.create_task(_sync_ml_notices_job())
    # And drain pending TG queue right away — no waiting for the first 2-min tick.
    _asyncio.create_task(_dispatch_pending_telegram_job())
    # Catch-up backfill (orders for last 7 days) — daily cron only does days=1,
    # so without this any restart after a multi-day stall would leave gaps in
    # ml_user_orders forever.
    _asyncio.create_task(_backfill_startup_kickoff())
    # Item caches refresh (stock, health, visits, questions, claims, promotions).
    # Normally runs at 03:00 UTC — but if scheduler was down, ml_user_items
    # стал stale (stock в TG не совпадает с ML UI). Kick on startup чтобы
    # stock в первой post-deploy notification был корректным.
    _asyncio.create_task(_nightly_refresh_all_users_job())


@app.on_event("shutdown")
async def _v2_shutdown() -> None:
    global _ml_scheduler
    if _ml_scheduler is not None:
        try:
            _ml_scheduler.shutdown(wait=False)
        except Exception:  # noqa: BLE001
            pass
        _ml_scheduler = None
    try:
        await ml_scraper.close()
    except Exception:  # noqa: BLE001
        pass
    try:
        await ml_scraper_chat.close()
    except Exception:  # noqa: BLE001
        pass
    await close_pool()

# ── Database ──
DATABASE_URL = os.environ.get("DATABASE_URL")


def get_db():
    return psycopg2.connect(DATABASE_URL)


def init_db():
    if not DATABASE_URL:
        return
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS uploads (
            id SERIAL PRIMARY KEY,
            filename TEXT NOT NULL,
            source_key TEXT,
            source_name TEXT,
            source_type TEXT,
            rows INTEGER,
            period TEXT,
            result JSONB,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)
    conn.commit()
    cur.close()
    conn.close()


@app.on_event("startup")
def on_startup():
    init_db()


_PROCESS_STARTED_AT = _time_mod.time()


@app.get("/health")
async def health():
    """Liveness plus the numbers that predict the failure we actually hit.

    On 2026-10-21 every sync endpoint started returning 500 with
    "RuntimeError: can't start new thread": threads abandoned by timed-out
    computes can never be reclaimed, so after ~2 weeks of uptime the process
    could not spawn another one. Nothing surfaced it — it was found by a user
    reporting the site was down.

    `threads` is the number to watch. A healthy process sits at a stable
    baseline; a steady climb across days means the leak is active again and
    the worker will fail once it reaches the container's ceiling.
    """
    import threading

    uptime_s = int(_time_mod.time() - _PROCESS_STARTED_AT)
    return {
        "status": "ok",
        "threads": threading.active_count(),
        "uptime_s": uptime_s,
        "uptime_h": round(uptime_s / 3600, 1),
        "pid": _os_mod.getpid(),
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
