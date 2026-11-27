-- Eventlar va foydalanuvchilar audit. python -m src.runsql sql/02_audit_events.sql --out reports/audit

-- 1. Event turlari (grafik uchun)
SELECT event_type, count(*) AS n, count(DISTINCT user_id) AS users, count(DISTINCT product_id) AS products
  FROM raw.events GROUP BY 1 ORDER BY n DESC;

-- 2. Haftalik dinamika
SELECT date_trunc('week', event_ts)::date AS week, count(*) AS events, count(DISTINCT user_id) AS users
  FROM raw.events GROUP BY 1 ORDER BY 1;

-- 3. Test foydalanuvchilar: eventlar soni bo'yicha guruhlar (cold = <= 3)
SELECT CASE WHEN coalesce(e.n, 0) = 0 THEN '0' WHEN e.n <= 3 THEN '1-3'
            WHEN e.n <= 20 THEN '4-20' ELSE '20+' END AS events_bucket,
       count(*) AS test_users
  FROM raw.test_users u
  LEFT JOIN (SELECT user_id, count(*) n FROM raw.events GROUP BY 1) e USING (user_id)
 GROUP BY 1 ORDER BY 1;

-- 4. Sessiya uzunligi (i2i uchun co-view signal)
SELECT percentile_cont(ARRAY[0.5, 0.9, 0.99]) WITHIN GROUP (ORDER BY n) AS items_per_session,
       avg(n) AS avg_items
  FROM (SELECT session_id, count(DISTINCT product_id) n FROM raw.events GROUP BY 1) t;

-- 5. Foydalanuvchilar: jins va region
SELECT coalesce(gender, '(bo''sh)') AS gender, region, count(*) AS users
  FROM raw.users GROUP BY 1, 2 ORDER BY users DESC;

-- 6. Test mahsulotlar: yangi / eski
SELECT is_new, count(*) AS items FROM raw.test_items GROUP BY 1;
