import os
import pickle
import streamlit as st
import pandas as pd

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain, RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.utilities import WikipediaAPIWrapper

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="InsightForge BI Assistant",
    page_icon="📊",
    layout="wide",
)

# ── Sidebar: Provider + API keys ────────────────────────────────────────────────
with st.sidebar:
    st.title("InsightForge")
    st.caption("AI-powered Business Intelligence Assistant")

    provider = st.radio(
        "LLM Provider",
        ["Groq (Free)", "OpenAI"],
        index=0,
        help="Groq is free. OpenAI requires credits.",
    )

    openai_key = ""
    groq_key = ""
    hf_key = ""

    if provider == "OpenAI":
        openai_key = os.environ.get("OPENAI_API_KEY") or st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Used for both chat and embeddings.",
        )
    else:
        groq_key = os.environ.get("GROQ_API_KEY") or st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Get a free key at console.groq.com",
        )
        hf_key = os.environ.get("HF_API_KEY") or st.text_input(
            "HuggingFace API Key",
            type="password",
            placeholder="hf_...",
            help="Used for free PDF embeddings. Get one at huggingface.co/settings/tokens",
        )

    st.divider()
    st.subheader("Data Sources")
    st.markdown("- `sales_data.csv` — 2,500 sales transactions")
    st.markdown("- `pdf-files/` — 4 BI research papers")
    st.markdown("- Wikipedia — live search context")

# ── Cached resources (run once per session) ─────────────────────────────────────

@st.cache_data(show_spinner="Loading sales data...")
def load_sales_data():
    df = pd.read_csv("sales_data.csv")
    df.columns = df.columns.str.lower()
    df["date"] = pd.to_datetime(df["date"])
    return df


def generate_advanced_data_summary(df):
    summary = {
        "total_sales": df["sales"].sum(),
        "average_sales": df["sales"].mean(),
        "median_sales": df["sales"].median(),
        "std_sales": df["sales"].std(),
        "sales_by_month": df.groupby(df["date"].dt.month)["sales"].sum(),
        "sales_by_product": df.groupby("product")["sales"].sum(),
        "sales_by_region": df.groupby("region")["sales"].sum(),
        "sales_by_age": df.groupby("customer_age")["sales"].mean(),
        "sales_by_gender": df.groupby("customer_gender")["sales"].sum(),
    }
    return f"""
ADVANCED SALES SUMMARY

Total Metrics:
- Total Sales: ${summary['total_sales']:,.2f}
- Average Sales: ${summary['average_sales']:,.2f}
- Median Sales: ${summary['median_sales']:,.2f}
- Standard Deviation: ${summary['std_sales']:,.2f}

Monthly Sales:
{summary['sales_by_month'].to_string()}

Product Analysis:
{summary['sales_by_product'].to_string()}

Region Performance:
{summary['sales_by_region'].to_string()}

Customer Insights:
Sales by Age:
{summary['sales_by_age'].to_string()}
Sales by Gender:
{summary['sales_by_gender'].to_string()}
"""


@st.cache_resource(show_spinner="Building knowledge base from PDFs (this runs once)...")
def build_vector_store(_provider: str, _openai_key: str, _hf_key: str):
    """Load PDFs, split, embed, return FAISS retriever. Cached per provider/key combo."""
    pdf_folder = "pdf-files/"
    documents = []
    for file in os.listdir(pdf_folder):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(pdf_folder, file))
            documents.extend(loader.load())

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    if _provider == "OpenAI":
        embeddings = OpenAIEmbeddings(openai_api_key=_openai_key)
    else:
        embeddings = HuggingFaceEndpointEmbeddings(
            model="sentence-transformers/all-mpnet-base-v2",
            huggingfacehub_api_token=_hf_key,
            task="feature-extraction",
        )

    vectordb = FAISS.from_documents(documents=texts, embedding=embeddings)
    return vectordb.as_retriever(search_kwargs={"k": 3})


def wiki_search(query: str) -> str:
    try:
        wikipedia = WikipediaAPIWrapper()
        return wikipedia.run(query)
    except Exception as e:
        return f"(Wikipedia search unavailable: {e})"


# ── Build LLM chains ────────────────────────────────────────────────────────────

def build_chains(provider: str, openai_key: str, groq_key: str):
    if provider == "OpenAI":
        llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7, openai_api_key=openai_key)
    else:
        llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7, api_key=groq_key)

    scenario_template = """
You are an expert AI sales analyst. Use the following context to provide
in-depth insights and actionable recommendations. Be specific and refer
to the data points provided.

Context:
{advanced_summary}

Question: {question}

Provide detailed analysis and recommendations:
"""
    prompt = PromptTemplate(
        template=scenario_template,
        input_variables=["advanced_summary", "question"],
    )
    llm_chain = LLMChain(prompt=prompt, llm=llm)

    return llm, llm_chain


# ── Core RAG function ───────────────────────────────────────────────────────────

def generate_rag_insight(question: str, llm_chain, retriever, advanced_summary: str, memory) -> str:
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm_chain.llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
    qa_result = qa_chain({"query": question})
    retrieved_docs = qa_result["source_documents"]

    wiki_context = wiki_search(question)

    combined_context = f"""
Advanced Summary:
{advanced_summary}

Retrieved Research Documents:
{[doc.page_content for doc in retrieved_docs]}

Wikipedia Context:
{wiki_context}

Previous Conversation:
{memory.load_memory_variables({}).get('chat_history', '')}
"""

    response = llm_chain.run(advanced_summary=combined_context, question=question)
    memory.save_context({"input": question}, {"output": response})
    return response


# ── Main UI ─────────────────────────────────────────────────────────────────────

st.title("InsightForge BI Assistant")
st.caption("Ask business questions — powered by your sales data, research PDFs, and Wikipedia.")

if provider == "OpenAI" and not openai_key:
    st.warning("Please enter your OpenAI API key in the sidebar to get started.")
    st.stop()
elif provider == "Groq (Free)" and (not groq_key or not hf_key):
    st.warning("Please enter both your Groq API key and HuggingFace API key in the sidebar to get started.")
    st.stop()

# Load data
df = load_sales_data()
advanced_summary = generate_advanced_data_summary(df)

# Build vector store (cached per provider/key combo)
retriever = build_vector_store(provider, openai_key, hf_key)

# Build chains
_, llm_chain = build_chains(provider, openai_key, groq_key)

# Session state: conversation history and memory (reset if provider changes)
if st.session_state.get("active_provider") != provider:
    st.session_state.active_provider = provider
    st.session_state.chat_history = []
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True
    )

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True
    )

# Display chat history
for q, a in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(a)

# Input
question = st.chat_input("Ask a business question, e.g. 'What are our top-selling products?'")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = generate_rag_insight(
                question,
                llm_chain,
                retriever,
                advanced_summary,
                st.session_state.memory,
            )
        st.write(answer)

    st.session_state.chat_history.append((question, answer))
