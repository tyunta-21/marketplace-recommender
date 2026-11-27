"""Foydalanuvchi sahifasi: oxirgi 10 harakat va 10 ta tavsiya (u2i)."""
import streamlit as st

from common import header, load, products, recs

header("Foydalanuvchi")
_, data, _ = load()
u2i, _ = recs()

n_events = data.events.groupby("user_id").size()
users = u2i.user_id.drop_duplicates().tolist()
user = st.selectbox("Foydalanuvchi", users,
                    format_func=lambda u: f"{u}  ({int(n_events.get(u, 0))} ta event)")

left, right = st.columns(2)
with left:
    st.subheader("Oxirgi 10 harakat")
    ev = data.events[data.events.user_id == user].sort_values("event_ts", ascending=False).head(10)
    if ev.empty:
        st.info("Tarixi yo'q: yangi foydalanuvchi (cold-start).")
    else:
        P = data.products.set_index("product_id")
        hist = ev.assign(Nomi=ev.product_id.map(P.title), Kategoriya=ev.product_id.map(P.category),
                         Event=ev.event_type, Sana=ev.event_ts.dt.strftime("%Y-%m-%d"))
        hist = hist[["Nomi", "Kategoriya", "Event", "Sana"]].reset_index(drop=True)
        hist.index = range(1, len(hist) + 1)
        st.dataframe(hist)
with right:
    st.subheader("10 ta tavsiya")
    r = u2i[u2i.user_id == user].sort_values("rank")
    st.dataframe(products(r.product_id, r.score.round(3)))
