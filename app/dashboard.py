"""T7 tavsiyalar dashboard'i. Ishga tushirish: streamlit run app/dashboard.py

Faqat o'z kompyuterda ishlaydi. Streamlit Cloud va boshqa saytlarga joylamang:
katalog ma'lumotlari jamoadan chiqmasligi kerak.
"""
import streamlit as st

from common import header, load

header("T7: tavsiyalar dashboard'i")

_, data, _ = load()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mahsulotlar", f"{len(data.products):,}".replace(",", " "))
c2.metric("Eventlar", f"{len(data.events):,}".replace(",", " "))
c3.metric("Test foydalanuvchilar", f"{len(data.test_users):,}".replace(",", " "))
c4.metric("Test mahsulotlar (i2i)", f"{len(data.test_items):,}".replace(",", " "))

st.markdown("""
Chap menyudan sahifani tanlang:
- Foydalanuvchi: foydalanuvchining oxirgi 10 harakati va unga 10 ta tavsiya (u2i);
- Mahsulot: mahsulot kartochkasi va 10 ta o'xshash mahsulot (i2i);
- Statistika: model xatolari tahlili (`reports/error_analysis/`).
""")
