import os
from typing import List, TypedDict
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langgraph.graph import StateGraph, END

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    try:
        from google.colab import userdata
        os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
    except Exception:
        pass

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"

embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
reranker = CrossEncoder(RERANK_MODEL)
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


class HybridRetriever:
    def __init__(self, docs: List[Document]):
        self.docs = docs
        self.vectorstore = FAISS.from_documents(docs, embeddings)
        self.tokenized_corpus = [doc.page_content.lower().split() for doc in docs]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def hybrid_search_and_rerank(self, query: str, top_k: int = 4) -> List[tuple]:
        dense_docs = self.vectorstore.similarity_search(query, k=8)

        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_top_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:8]
        sparse_docs = [self.docs[i] for i in bm25_top_idx]

        rrf_scores = {}
        doc_map = {}
        for rank, doc in enumerate(dense_docs):
            key = doc.page_content[:120]
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (60 + rank)
        for rank, doc in enumerate(sparse_docs):
            key = doc.page_content[:120]
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (60 + rank)

        fused_docs = [doc_map[k] for k, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:8]]

        pairs = [[query, d.page_content] for d in fused_docs]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(fused_docs, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


def build_retriever_from_pdfs(pdf_paths: List[str]) -> HybridRetriever:
    all_docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        pages = loader.load()
        for p in pages:
            p.metadata["source_name"] = os.path.basename(path)
        all_docs.extend(pages)

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
    chunks = splitter.split_documents(all_docs)
    return HybridRetriever(chunks)


class GraphState(TypedDict):
    query: str
    retrieved_with_scores: List[tuple]
    is_relevant: bool
    answer: str
    verification_status: str


def build_rag_graph(retriever: HybridRetriever):
    def retrieve_node(state: GraphState):
        results = retriever.hybrid_search_and_rerank(state["query"], top_k=4)
        return {"retrieved_with_scores": results}

    def grade_node(state: GraphState):
        top_score = float(state["retrieved_with_scores"][0][1]) if state["retrieved_with_scores"] else -10.0
        return {"is_relevant": top_score > -2.5}

    def generate_node(state: GraphState):
        if not state["is_relevant"]:
            return {
                "answer": "Uploaded documents mein is sawal ka reliable jawab nahi mila. Kripya koi relevant topic ya rule poochein.",
                "verification_status": "ABSTAINED (Low Retrieval Confidence)",
            }

        context_blocks = []
        for idx, (doc, score) in enumerate(state["retrieved_with_scores"], 1):
            src = doc.metadata.get("source_name", "doc")
            pg = doc.metadata.get("page", 0) + 1
            context_blocks.append(f"[{idx}] ({src}, Page {pg}): {doc.page_content}")

        context_str = "\n\n".join(context_blocks)
        prompt = f"""You are a strict enterprise RAG assistant.
Answer ONLY using the provided context. Cite source numbers like [1], [2] for every factual claim.
If the context does not contain the answer, say you do not have enough evidence.

Context:
{context_str}

Question: {state['query']}
Answer:"""
        response = llm.invoke(prompt)
        return {"answer": response.content}

    def verify_node(state: GraphState):
        if not state["is_relevant"]:
            return {"verification_status": state["verification_status"]}
        has_citation = any(f"[{i}]" in state["answer"] for i in range(1, 5))
        status = "VERIFIED (Grounded with Citations)" if has_citation else "WARNING (Check Citations)"
        return {"verification_status": status}

    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("verify", verify_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade")
    workflow.add_edge("grade", "generate")
    workflow.add_edge("generate", "verify")
    workflow.add_edge("verify", END)

    return workflow.compile()

