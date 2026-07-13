import os
import requests
import streamlit as st

CHATBOT_URL = os.getenv("CHATBOT_URL", "http://localhost:8000/hospital-rag-agent")

st.set_page_config(
    page_title="MedGraph AI",
    page_icon="🏥",
    layout="wide",
)

st.markdown("""
    <style>
        .main { background-color: #f8f9fa; }
        .stChatMessage { border-radius: 12px; padding: 8px; }
        .stSidebar { background-color: #1a1a2e; color: white; }
        .stSidebar h1, .stSidebar h2, .stSidebar h3 { color: #e94560; }
        .stSidebar p, .stSidebar li { color: #a8b2d8; }
    </style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("# MedGraph AI")
    st.markdown("### About")
    st.markdown("""
    A clinical intelligence chatbot powered by LangChain, Neo4j, and OpenAI.
    Ask questions about hospital data, patient reviews, and physician information.
    Search real-time medical research via PubMed and look up drug information from the FDA database.
    """)
    st.markdown("### Example Questions")
    st.markdown("**Hospital Data**")
    examples = [
        "Which hospitals are in the system?",
        "What is the current wait time at wallace-hamilton hospital?",
        "What is the average billing amount for Medicaid visits?",
        "Which physician has the lowest average visit duration?",
        "What are patients saying about the nursing staff at Castaneda-Hardy?",
        "What was the total billing amount charged to each payer for 2023?",
        "What is the average billing amount per day for Aetna patients?",
        "Which state had the largest percent increase in Medicaid visits from 2022 to 2023?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex

    st.markdown("**Medical Research (PubMed)**")
    pubmed_examples = [
        "What does recent research say about metformin for Type 2 diabetes?",
        "What are the latest treatment protocols for metformin in Type 2 diabetes patients with renal failure?",
        "What is the current research on SGLT2 inhibitors?",
    ]
    for ex in pubmed_examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex

    st.markdown("**Drug Information (FDA)**")
    drug_examples = [
        "What are the warnings and side effects of lisinopril?",
        "What is metformin used for and what are its side effects?",
        "What are the dosage instructions for atorvastatin?",
    ]
    for ex in drug_examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.markdown("## Hospital System Chatbot")
st.caption("Powered by Graph RAG, Neo4j Knowledge Graph, and LangChain Agents")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["output"])
        if "explanation" in msg and msg["role"] == "assistant":
            with st.expander("How was this generated?"):
                st.info(msg["explanation"])

if "pending" in st.session_state:
    prompt = st.session_state.pop("pending")
else:
    prompt = st.chat_input("Ask about patients, hospitals, physicians, billing...")

if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "output": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Searching for an answer..."):
            try:
                response = requests.post(CHATBOT_URL, json={"text": prompt})
                if response.status_code == 200:
                    output_text = response.json()["output"]
                    explanation = response.json()["intermediate_steps"]
                else:
                    output_text = "An error occurred. Please try rephrasing your question."
                    explanation = output_text
            except Exception as e:
                output_text = f"Could not connect to backend: {str(e)}"
                explanation = output_text

        st.markdown(output_text)
        with st.expander("How was this generated?"):
            st.info(explanation)

    st.session_state.messages.append({
        "role": "assistant",
        "output": output_text,
        "explanation": explanation,
    })