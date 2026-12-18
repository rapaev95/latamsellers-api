-- 002: «Вводный этап» и «Просчёт товара».
--
-- Вводный этап — одна запись на пользователя; правки переписывают её.
-- Просчёт, пока он в работе, считает по текущим цифрам вводного этапа;
-- «Сохранить в портфель» копирует их в просчёт, и дальше они не меняются.
-- Сотрудник проекта работает во вводном этапе и просчётах владельца:
-- `user_id` в обеих таблицах — владелец.
--
-- Запуск один раз. Повторный запуск упадёт на CREATE TABLE — так и задумано:
-- таблицу с другой структурой молча не пропускаем.

BEGIN;

CREATE TABLE calc_intro (
  user_id            integer PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
  -- Шаг «Рынок»
  market             text CHECK (market IN ('ml-br', 'ml-mx', 'ml-cl', 'ml-global', 'amazon-br', 'amazon-us')),
  -- Шаг «Юр. контур и налог»
  has_residency      boolean,
  contour            text CHECK (contour IN ('rented', 'own_no_residency', 'resident', 'resident_partner')),
  company_state      text NOT NULL DEFAULT 'SP'
                     CHECK (company_state IN ('SP', 'RJ', 'MG', 'SC', 'PR', 'BA', 'RS', 'DF', 'OTHER')),
  -- Шаг «Капитал и цель»: пусто, пока человек не ввёл; хранится ровно введённое.
  capital_usd        numeric CHECK (capital_usd >= 0),
  target_profit_usd  numeric CHECK (target_profit_usd >= 0),
  net_margin_pct     numeric CHECK (net_margin_pct >= 0),
  target_roi_pct     numeric CHECK (target_roi_pct >= 0),
  -- Шаг, на котором человек остановился (с 1).
  current_step       smallint NOT NULL DEFAULT 1 CHECK (current_step >= 1),
  -- Когда нажал «Начать просчёт товара».
  completed_at       timestamptz,
  created_at         timestamptz NOT NULL DEFAULT now(),
  updated_at         timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE product_calcs (
  id                     bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  user_id                integer NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  -- Проект владельца (`user_data` → `projects`, по имени — как `project_name`
  -- в остальных таблицах). Пусто — у клиента ещё нет проекта. Есть ли такой
  -- проект у владельца, проверяет ручка: проекты хранятся не таблицей.
  project_name           text,
  -- Запись появляется, когда на вкладке «Товар» введён товар.
  product_name           text NOT NULL CHECK (btrim(product_name) <> ''),
  -- Вкладка, на которой человек остановился (с 1).
  current_step           smallint NOT NULL DEFAULT 1 CHECK (current_step >= 1),
  -- Вердикт: да / доработать / нет.
  verdict                text CHECK (verdict IN ('go', 'fix', 'no')),
  -- Снимок вводного этапа: пусто, пока просчёт в работе; заполняется
  -- по «Сохранить в портфель».
  market                 text CHECK (market IN ('ml-br', 'ml-mx', 'ml-cl', 'ml-global', 'amazon-br', 'amazon-us')),
  has_residency          boolean,
  contour                text CHECK (contour IN ('rented', 'own_no_residency', 'resident', 'resident_partner')),
  company_state          text CHECK (company_state IN ('SP', 'RJ', 'MG', 'SC', 'PR', 'BA', 'RS', 'DF', 'OTHER')),
  capital_usd            numeric CHECK (capital_usd >= 0),
  target_profit_usd      numeric CHECK (target_profit_usd >= 0),
  net_margin_pct         numeric CHECK (net_margin_pct >= 0),
  target_roi_pct         numeric CHECK (target_roi_pct >= 0),
  -- Когда сохранён в портфель.
  added_to_portfolio_at  timestamptz,
  created_at             timestamptz NOT NULL DEFAULT now(),
  updated_at             timestamptz NOT NULL DEFAULT now(),
  -- В портфель попадает только «да» и только с полным снимком.
  CONSTRAINT product_calcs_portfolio_check CHECK (
    added_to_portfolio_at IS NULL OR (
      verdict = 'go'
      AND market IS NOT NULL AND has_residency IS NOT NULL
      AND contour IS NOT NULL AND company_state IS NOT NULL
      AND capital_usd IS NOT NULL AND target_profit_usd IS NOT NULL
      AND net_margin_pct IS NOT NULL AND target_roi_pct IS NOT NULL
    )
  )
);

CREATE INDEX product_calcs_user_idx ON product_calcs (user_id, updated_at DESC);

COMMIT;
