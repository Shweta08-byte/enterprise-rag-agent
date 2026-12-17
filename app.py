import tempfile
import streamlit as st
from rag_engine import build_retriever_from_pdfs, build_rag_graph

st.set_page_config(page_title="Enterprise Hybrid RAG Agent", layout="wide")
st.title("Domain-Specific Hybrid RAG & Citation Assistant")
st.caption("BM25 + FAISS Vector Search • Cross-Encoder Reranking • LangGraph Verification Guardrails")

with st.sidebar:
    st.header("1. Upload Knowledge Base")
    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    process_btn = st.button("Build Hybrid Index", type="primary")

    if process_btn and uploaded_files:
        with st.spinner("Chunking PDFs & building BM25 + FAISS index..."):
            temp_paths = []
            for file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(file.read())
                    temp_paths.append(tmp.name)

            retriever = build_retriever_from_pdfs(temp_paths)
            st.session_state["rag_graph"] = build_rag_graph(retriever)
            st.success(f"Indexed {len(uploaded_files)} PDF(s) successfully!")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ask a question from your uploaded PDFs...")
if query:
    if "rag_graph" not in st.session_state:
        st.warning("Pehle sidebar se PDF upload karke 'Build Hybrid Index' par click karein.")
    else:
        st.session_state["messages"].append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Running LangGraph pipeline (Hybrid Search -> Rerank -> Verify)..."):
                result = st.session_state["rag_graph"].invoke({"query": query})
                st.markdown(result["answer"])
                st.caption(f"Guardrail Status: **{result['verification_status']}**")

                with st.expander("View Retrieved Sources & Reranker Scores"):
                    for idx, (doc, score) in enumerate(result["retrieved_with_scores"], 1):
                        src = doc.metadata.get("source_name", "PDF")
                        pg = doc.metadata.get("page", 0) + 1
                        st.markdown(f"**[{idx}] {src} — Page {pg}** | Reranker Score: `{score:.3f}`")
                        st.write(doc.page_content[:400] + "...")
                        st.divider()

        st.session_state["messages"].append({"role": "assistant", "content": result["answer"]})
