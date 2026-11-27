# Content-based recommender for a marketplace (T7)

![tests](https://github.com/tyunta-21/marketplace-recommender/actions/workflows/tests.yml/badge.svg)
![notebooks](https://github.com/tyunta-21/marketplace-recommender/actions/workflows/notebooks.yml/badge.svg)

A team project from an ML course (November 2026): a content-based recommendation system for an
Uzbek-language e-commerce catalog, scored on a live course leaderboard.

**Result: score 0.1292, status "excellent"** (baseline 0.0716, pass 0.1033, excellent 0.1239), +80 % over the baseline.

> This is a public copy of a private course repository. The course database, its credentials and
> all catalog data are not included. Everything here runs on a built-in **synthetic dataset**.

## Task

Two kinds of top-10 lists, built from item content (title, category, brand, color, gender, material, price):

- **u2i**: 10 items for every test user;
- **i2i**: 10 similar items for every test item, including **new items with no interaction history**.

The data is released day by day in rounds. Each round is scored on the hidden 14 days that follow, with at most
10 submissions per day. Score = 0.7 · NDCG@10(u2i) + 0.3 · NDCG@10(i2i).

## Approach

1. **Item vector** = `√w_text · text ⊕ √w_struct · struct`, each block L2-normalised, so
   `cos = w_text · cos_text + w_struct · cos_struct`.
   - text: TF-IDF on words (1–2 grams) + character 3–5 grams; Uzbek normalisation (o'/g' apostrophes, Cyrillic → Latin);
   - struct: one-hot category, brand, color, gender, material and a price bucket inside the category.
2. **i2i**: content cosine + co-view from sessions + popularity, with bonuses for the same category and a similar price.
   New items borrow co-view from their nearest content neighbours (2-hop).
3. **u2i**: user profile = time-decayed sum of the vectors of items they interacted with,
   plus global and segment popularity; already seen items are excluded.
4. **Cold start**: users without history get popular items in their segment; new items get category-mean popularity
   and a guaranteed slot (quota) in every list.

All weights live in [`config.yaml`](config.yaml) and can be overridden from the command line (`--set u2i.w_pop=0.5`).

## Results

Leaderboard submissions (round 2). One or two parameters changed per run, so the effect of each change is visible.

| run | change vs previous run | u2i NDCG | i2i NDCG | score | status |
|---|---|---:|---:|---:|---|
| 36 | baseline (category popularity) | | | 0.0716 | baseline |
| 37 | content (TF-IDF + struct) + co-view | 0.0699 | 0.1368 | 0.0900 | below pass |
| 39 | tuned co-view weights | 0.0770 | 0.1719 | 0.1055 | pass |
| 41 | longer user memory (half-life 90 d), i2i popularity | 0.0817 | 0.1925 | 0.1150 | pass |
| 43 | equal event weights in the profile, u2i co-view off | 0.0934 | 0.1959 | 0.1241 | excellent |
| 44 | allow already seen items in u2i | 0.0329 | 0.1959 | 0.0818 | below pass |
| **46** | **run 43 + i2i: same category, price, 2-hop co-view** | **0.0934** | **0.2128** | **0.1292** | **excellent** |

Offline comparison of vectorisations (i2i / u2i NDCG@10, same split and seed):

| variant | i2i | u2i |
|---|---:|---:|
| TF-IDF words | 0.174 | 0.057 |
| BM25 words | 0.171 | 0.057 |
| TF-IDF char n-grams | 0.183 | 0.059 |
| words + char n-grams | 0.189 | 0.061 |
| structural one-hot | 0.199 | 0.059 |
| text + structure | 0.211 | 0.063 |
| final config (+ co-view, popularity) | 0.322 | 0.063 |

What we learned:

- Offline validation did not match the leaderboard at first: 38 % of the test items were new and had no co-view.
  We fixed it by matching the share of new items offline and scoring new and old items separately.
- A user's whole history matters: a short memory (half-life 7 days) hurt u2i, 365 days was best.
- Equal weights for view / cart / purchase described taste better than the metric's 1/2/3/4 gains (u2i 0.082 → 0.093).
- Recommending already seen items looked good offline but dropped u2i from 0.093 to 0.033 on the leaderboard:
  the choice of offline ground truth can flip a conclusion.
- One guaranteed new item per list raised new-item Recall@10 from 0.06 % to 4.6 % at no cost to the overall score.

Error analysis: quality grows with user history, new items are harder than old ones.

![errors by history](reports/figures/xatolar_tarix.png)
![errors by category](reports/figures/xatolar_kategoriya.png)

## Dashboard

A local Streamlit app shows a user's history with their 10 recommendations, an item card with 10 similar items,
and the error analysis. The screenshots below use the synthetic dataset.

![dashboard](reports/figures/dashboard.png)
![similar items](reports/figures/dashboard_item.png)
![user page](reports/figures/dashboard_user.png)

## Run it

Python 3.11+. No database is needed: everything below uses the synthetic dataset.

```bash
pip install -r requirements.txt
pytest -q                                   # 28 tests
python -m src.repro                         # reproducibility check: two runs + reference score
python -m src.evaluate --source synthetic   # offline evaluation

pip install -r requirements-app.txt
streamlit run app/dashboard.py              # http://localhost:8501
```

With a PostgreSQL database of the same schema, put the credentials in `.env` (see `.env.example`) and use
`python -m src.download` and `python -m src.recommend --run-name <name> --dry-run`.

## Structure

| path | what |
|---|---|
| `config.yaml` | all weights |
| `src/text.py` | Uzbek text normalisation |
| `src/vectors.py` | TF-IDF / BM25, char n-grams, structural one-hot, optional sentence embeddings |
| `src/profiles.py` | user profiles with time decay, popularity |
| `src/models.py` | u2i and i2i models, cold start, new-item quota |
| `src/evaluate.py` | offline validation, warm / cold segments, cold-start test, grid search |
| `src/error_analysis.py` | quality by user history, category, new / old items |
| `src/repro.py` | reproducibility check used in CI |
| `src/data.py` | PostgreSQL loader, local cache, synthetic dataset |
| `app/` | Streamlit dashboard |
| `tests/` | pytest |
| `notebooks/` | data audit and validation notebooks |
| `.github/workflows/` | CI: tests with coverage, reproducibility, notebooks, Docker build |

## Team

A team of five. Roles:

| role | member |
|---|---|
| ML engineer, team lead: model, weight tuning, submissions, code review | Khafizullo (Zhenya) |
| Data engineer: data audit, offline validation, cold-start test, vectorisation comparison | Aziz |
| Analyst: audit charts, i2i examples, error analysis, Streamlit dashboard | Abdulloh |
| MLOps: GitHub Actions CI, Docker | Ozoda |
| QA: clean-install check, edge-case tests, glossary | Asad |

---

**Кратко по-русски.** Учебный командный проект: content-based рекомендации (u2i и i2i) для каталога
маркетплейса на узбекском. TF-IDF по словам и символам + структурные признаки, co-view, популярность, cold-start.
Лучший результат на лидерборде курса 0.1292 (excellent, baseline 0.0716). Данные и доступ к базе курса не включены,
код работает на синтетических данных.
