import streamlit as st
import warnings
warnings.filterwarnings('ignore')

import os
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from transformers import pipeline as hf_pipeline
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()

INDEX_PATH  = 'faiss_index'
EMBED_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
LLM_MODEL   = 'google/flan-t5-base'

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

@st.cache_resource(show_spinner='Loading JD knowledge base...')
def load_chain():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    vectorstore = FAISS.load_local(
        INDEX_PATH, embeddings, allow_dangerous_deserialization=True
    )
    pipe = hf_pipeline(
        'text2text-generation',
        model=LLM_MODEL,
        max_new_tokens=300,
        do_sample=False
    )
    llm = HuggingFacePipeline(pipeline=pipe)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    prompt = ChatPromptTemplate.from_template("""
You are a helpful placement assistant for IIT BHU students.
Answer the student's question using ONLY the job description information below.
If the answer is not in the JDs, say "I don't have that information in the JDs."
Be specific — mention company names, required skills, and eligibility criteria when available.

Context:
{context}

Question: {question}

Answer:
""")

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain, vectorstore, embeddings

st.set_page_config(
    page_title='BHU JD Buddy',
    page_icon='🎓',
    layout='centered'
)

st.title('🎓 JD Buddy')
st.caption('Ask anything about the ~200 company JDs — skills, CTC, eligibility, roles, and more.')

with st.sidebar:
    st.header('💡 Try asking...')
    examples = [
        'Which companies are hiring for data science roles?',
        'What Python skills are needed for ML roles?',
        'Which companies require CGPA above 8?',
        'What is the CTC offered by finance companies?',
        'Which roles require SQL knowledge?',
        'What should I study for a product management role?',
        'Which companies accept students from all branches?',
        'What projects should I have for software roles?',
    ]
    for q in examples:
        if st.button(q, key=q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    if st.button('🗑️ Clear chat', use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = ''
        st.rerun()

if 'messages'          not in st.session_state:
    st.session_state.messages          = []
if 'pending_question'  not in st.session_state:
    st.session_state.pending_question  = ''

rag_chain, vectorstore, embeddings = load_chain()

for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.write(msg['content'])
        if msg['role'] == 'assistant' and msg.get('sources'):
            with st.expander('📄 Source JD chunks'):
                for i, src in enumerate(msg['sources']):
                    st.caption(f"Chunk {i+1} — Page {src['page']}")
                    st.text(src['snippet'])

if st.session_state.pending_question:
    user_input = st.session_state.pending_question
    st.session_state.pending_question = ''
else:
    user_input = st.chat_input('Ask about any JD — company, skills, eligibility...')

if user_input:
    
    st.session_state.messages.append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.write(user_input)

    with st.chat_message('assistant'):
        with st.spinner('Searching JDs...'):
            answer = rag_chain.invoke(user_input)

            # Fetch source chunks separately for display
            source_docs = vectorstore.as_retriever(
                search_kwargs={"k": 4}
            ).invoke(user_input)
            sources = [
                {'page': doc.metadata.get('page', '?'), 'snippet': doc.page_content[:250]}
                for doc in source_docs
            ]

        st.write(answer)
        with st.expander('📄 Source JD chunks'):
            for i, src in enumerate(sources):
                st.caption(f"Chunk {i+1} — Page {src['page']}")
                st.text(src['snippet'])

    st.session_state.messages.append({
        'role': 'assistant',
        'content': answer,
        'sources': sources
    })