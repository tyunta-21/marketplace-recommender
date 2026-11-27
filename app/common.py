"""Dashboard uchun umumiy qism: ma'lumot va tavsiyalar bir marta hisoblanadi (st.cache_resource)."""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]          # loyiha papkasi (app/ ning bir pog'ona yuqorisi)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config                  # noqa: E402
from src.data import TABLES, load_db, make_synthetic, to_ts   # noqa: E402
from src.models import run_all                      # noqa: E402

K = 10          # ro'yxat uzunligi
N_USERS = 300   # tezlik uchun: faqat birinchi 300 test foydalanuvchi


@st.cache_resource(show_spinner="Ma'lumot yuklanmoqda...")
def load():
    """data/cache bo'lsa haqiqiy ma'lumot (bazaga ulanmaydi), bo'lmasa sintetik."""
    cfg = load_config(str(ROOT / "config.yaml"))
    cache = ROOT / "data" / "cache"
    if all((cache / f"{t}.pkl").exists() for t in TABLES):
        data = load_db(cfg, cache_dir=str(cache))
        source = f"Haqiqiy ma'lumot: data/cache (as_of {data.meta['as_of']})"
    else:
        data = make_synthetic()
        source = "Sintetik ma'lumot: data/cache topilmadi"
    return cfg, data, source


@st.cache_resource(show_spinner="Tavsiyalar hisoblanmoqda (bir marta)...")
def recs():
    """Tayyor model funksiyasi run_all: u2i va i2i tavsiyalar."""
    cfg, data, _ = load()
    now = to_ts(data.meta["as_of"], end_of_day=True)
    users = data.test_users.user_id.to_numpy()[:N_USERS]
    targets = data.test_items.product_id.to_numpy()
    u2i, i2i, _ = run_all(data, cfg, now, users, targets, K)
    return u2i, i2i


def header(title):
    """Sahifa sarlavhasi va qaysi ma'lumot ishlatilayotgani."""
    st.set_page_config(page_title=f"T7: {title}", layout="wide")
    st.title(title)
    st.caption(load()[2])


def products(ids, scores=None):
    """Mahsulotlar jadvali: nomi, kategoriya, brend, narx va yangi mahsulot belgisi."""
    _, data, _ = load()
    new = set(data.test_items.loc[data.test_items.is_new, "product_id"])
    df = (data.products.set_index("product_id")
          .reindex(list(ids))[["title", "category", "brand", "price"]]
          .reset_index())
    df.columns = ["ID", "Nomi", "Kategoriya", "Brend", "Narx"]
    df["Yangi"] = df["ID"].map(lambda p: "yangi" if p in new else "")
    if scores is not None:
        df["score"] = list(scores)
    df.index = range(1, len(df) + 1)
    return df
