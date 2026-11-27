-- Katalog audit (raw.products). Har bir so'rov natijasi: python -m src.runsql sql/01_audit_catalog.sql --out reports/audit

-- 1. Umumiy hajm
SELECT count(*) AS products, count(DISTINCT category) AS categories, count(DISTINCT brand) AS brands,
       count(DISTINCT color) AS colors, count(DISTINCT material) AS materials,
       min(created_at) AS first_created, max(created_at) AS last_created
  FROM raw.products;

-- 2. Bo'sh maydonlar va noto'g'ri narx
SELECT count(*) FILTER (WHERE coalesce(trim(title), '') = '')    AS empty_title,
       count(*) FILTER (WHERE coalesce(trim(category), '') = '') AS no_category,
       count(*) FILTER (WHERE coalesce(trim(brand), '') = '')    AS no_brand,
       count(*) FILTER (WHERE coalesce(trim(color), '') = '')    AS no_color,
       count(*) FILTER (WHERE coalesce(trim(gender), '') = '')   AS no_gender,
       count(*) FILTER (WHERE coalesce(trim(material), '') = '') AS no_material,
       count(*) FILTER (WHERE price IS NULL OR price <= 0)       AS bad_price,
       count(*) FILTER (WHERE available_from < created_at)       AS available_before_created
  FROM raw.products;

-- 3. Takroriy sarlavhalar
SELECT lower(trim(title)) AS title, count(*) AS n
  FROM raw.products GROUP BY 1 HAVING count(*) > 1 ORDER BY n DESC LIMIT 30;

-- 4. Kategoriyalar: soni va narx (grafik uchun)
SELECT category, count(*) AS products,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY price) AS median_price,
       min(price) AS min_price, max(price) AS max_price
  FROM raw.products GROUP BY 1 ORDER BY products DESC;

-- 5. Brend, rang, material, jins yozilishidagi variantlar (registr / bo'sh joy)
SELECT 'brand' AS field, lower(trim(brand)) AS norm, array_agg(DISTINCT brand) AS variants, count(*) AS n
  FROM raw.products GROUP BY 2 HAVING count(DISTINCT brand) > 1
UNION ALL
SELECT 'color', lower(trim(color)), array_agg(DISTINCT color), count(*)
  FROM raw.products GROUP BY 2 HAVING count(DISTINCT color) > 1
UNION ALL
SELECT 'material', lower(trim(material)), array_agg(DISTINCT material), count(*)
  FROM raw.products GROUP BY 2 HAVING count(DISTINCT material) > 1;

-- 6. Rang / jins / material taqsimoti
SELECT 'color' AS field, color AS value, count(*) AS n FROM raw.products GROUP BY 2
UNION ALL SELECT 'gender', gender, count(*) FROM raw.products GROUP BY 2
UNION ALL SELECT 'material', material, count(*) FROM raw.products GROUP BY 2
ORDER BY 1, 3 DESC;

-- 7. Yangi mahsulotlar va tarixi yo'q mahsulotlar
SELECT (t.product_id IS NOT NULL AND t.is_new) AS is_new_test_item,
       count(*) AS products,
       count(*) FILTER (WHERE NOT EXISTS (SELECT 1 FROM raw.events e WHERE e.product_id = p.product_id)) AS without_events
  FROM raw.products p LEFT JOIN raw.test_items t USING (product_id)
 GROUP BY 1;
