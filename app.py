"""Streamlit UI: 'Ask' (plain RAG with sources) and 'Plan a trip' (tool-calling agent + map).

Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from src.pr_guide.config import LLM_PROVIDER, TOP_K
from src.pr_guide.rag import answer
from src.pr_guide.retrieve import Retriever

st.set_page_config(page_title="Hitchhiker's Guide to Puerto Rico", page_icon="🌴", layout="wide")


@st.cache_resource
def get_retriever():
    return Retriever()


retriever = get_retriever()
st.title("🌴 The Hitchhiker's Guide to Puerto Rico")
mode = st.sidebar.radio("Mode", ["Ask (RAG)", "Plan a trip (agent)"])
k = st.sidebar.slider("Chunks retrieved (top-k)", 1, 10, TOP_K)
if not LLM_PROVIDER:
    st.sidebar.warning("No ANTHROPIC_API_KEY or OPENAI_API_KEY: Ask mode shows retrieved sources only; the agent is off.")

if mode == "Ask (RAG)":
    st.caption("Ask anything about Puerto Rico's landmarks and towns. Every answer cites its sources.")
    q = st.chat_input("e.g. Where can I hike in a rainforest?")
    if "ask_log" not in st.session_state:
        st.session_state.ask_log = []
    if q:
        st.session_state.ask_log.append(answer(q, retriever, k=k))
    for res in st.session_state.ask_log:
        with st.chat_message("user"):
            st.write(res["question"])
        with st.chat_message("assistant"):
            st.write(res["answer"])
            with st.expander(f"Sources ({len(res['sources'])})"):
                for i, h in enumerate(res["sources"], 1):
                    st.markdown(f"**[{i}] {h.chunk['name']}**, {h.chunk['section']} · similarity {h.score:.2f}")
                    st.caption(h.chunk["text"][:500])

else:
    if not LLM_PROVIDER:
        st.info("Set ANTHROPIC_API_KEY (or OPENAI_API_KEY) in .env to use the planner.")
        st.stop()
    from src.pr_guide.agent import TravelAgent
    if "agent" not in st.session_state:
        st.session_state.agent = TravelAgent(retriever)
        st.session_state.chat = [("assistant", "Hi! When are you travelling to Puerto Rico, and what do you enjoy?")]
    agent = st.session_state.agent
    left, right = st.columns([3, 2])
    with left:
        for role, text in st.session_state.chat:
            with st.chat_message(role):
                st.write(text)
        msg = st.chat_input("Tell me your dates and interests…")
        if msg:
            st.session_state.chat.append(("user", msg))
            with st.spinner("Planning…"):
                st.session_state.chat.append(("assistant", agent.chat(msg)))
            st.rerun()
    with right:
        st.subheader("Your list")
        visits = agent.tools.get_visit_list()
        if visits:
            df = pd.DataFrame(visits).dropna(subset=["lat", "lon"])
            st.map(df, latitude="lat", longitude="lon", size=400)
            for v in visits:
                st.write(f"📍 {v['name']}")
        else:
            st.caption("Locked places will appear here and on the map.")
        with st.expander("Tool calls (trace)"):
            for t in agent.trace[-10:]:
                st.json(t, expanded=False)
