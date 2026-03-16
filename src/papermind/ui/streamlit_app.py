"""Minimal Streamlit UI for local PaperMind demos."""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="PaperMind", layout="wide")
st.title("PaperMind")
st.caption("Citation-grounded scientific literature assistant")

query = st.text_input("Ask a scientific literature question", value="What methods are used for scientific document retrieval?")

if st.button("Run"):
    st.subheader("Answer")
    st.write("Demo placeholder: grounded answer generation will appear here.")
    st.subheader("Citations")
    st.write(["paper-1", "paper-2"])
