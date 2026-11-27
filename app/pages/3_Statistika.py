"""Statistika sahifasi: model xatolari tahlili jadvallari (reports/error_analysis/*.csv)."""
import pandas as pd
import streamlit as st

from common import ROOT, header

header("Statistika")
files = sorted((ROOT / "reports" / "error_analysis").glob("*.csv"))
if not files:
    st.info("reports/error_analysis/ bo'sh. Avval: python -m src.error_analysis")

for f in files:
    df = pd.read_csv(f)
    st.subheader(f.stem)
    if "ndcg" in df.columns:
        st.bar_chart(df.set_index(df.columns[0])["ndcg"])
    st.dataframe(df)
