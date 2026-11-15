import streamlit as st
import pandas as pd
from lab15_simulation import df_metrics, mv_labels, ds_labels, true_labels, accuracy_score

st.title("Дашборд контролю якості анотацій (Лабораторна №15)")

st.header("1. Рейтинг та точність анотаторів")
st.dataframe(df_metrics)

st.header("2. Порівняння методів агрегації (Денойзинг)")
col1, col2 = st.columns(2)
with col1:
    st.metric("Точність Majority Vote", f"{accuracy_score(true_labels, mv_labels):.2%}")
with col2:
    st.metric("Точність Dawid-Skene", f"{accuracy_score(true_labels, ds_labels):.2%}")
