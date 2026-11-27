"""Mahsulot sahifasi: kartochka va 10 ta o'xshash mahsulot (i2i)."""
import streamlit as st

from common import header, load, products, recs

header("Mahsulot")
_, data, _ = load()
_, i2i = recs()

P = data.products.set_index("product_id")
new = set(data.test_items.loc[data.test_items.is_new, "product_id"])
only_new = st.checkbox("Faqat yangi mahsulotlar (tarixi yo'q)")
items = [p for p in i2i.product_id.drop_duplicates() if not only_new or p in new]
item = st.selectbox("Mahsulot", items, format_func=lambda p: f"{P.title.get(p, p)}  ({p})")

row = P.loc[item]
st.subheader(f"{row.title}" + ("  ·  yangi" if item in new else ""))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Kategoriya", row.category)
c2.metric("Brend", row.brand)
c3.metric("Narx, so'm", f"{row.price:,.0f}".replace(",", " "))
c4.metric("Rang / material", f"{row.color or '-'} / {row.material or '-'}")

st.subheader("10 ta o'xshash mahsulot")
r = i2i[i2i.product_id == item].sort_values("rank")
st.dataframe(products(r.similar_id, r.score.round(3)))
