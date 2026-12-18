-- 003: ползунки «Капитала и цели» во вводном этапе.
--
-- Пусто — человек ползунок не трогал, он стоит на начальном положении.
--
-- Запуск один раз, после 002. Повторный запуск упадёт на ADD COLUMN.

BEGIN;

ALTER TABLE calc_intro
  -- «при цене», $ за штуку
  ADD COLUMN sale_price_usd numeric  CHECK (sale_price_usd > 0),
  -- «оборот денег», дней
  ADD COLUMN turnover_days  smallint CHECK (turnover_days > 0);

COMMIT;
