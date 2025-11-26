# app.py

import streamlit as st
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from config import Config
from model import load_model, load_vocab
from elasticsearch_client import ElasticSearchClient
from retriever import CustomRetriever

def main():
    st.title("Persian Scientific Documents Chatbot")

    # Load configurations and models
    with st.spinner("Loading models and configurations..."):
        config = Config()

        # Load vocabulary and model
        vocab_to_idx, idx_to_vocab = load_vocab(config.VOCAB_PATH)
        sgns_model = load_model(
            filepath = config.MODEL_PATH,
            vocab_size = len(vocab_to_idx),
            embedding_dim = config.EMBEDDING_DIM,
            device = config.DEVICE  # Ensure this attribute exists in your Config class
        )
        # Initialize Elasticsearch client
        es_client = ElasticSearchClient(
            host = config.ES_HOST,
            username = config.ES_USERNAME,
            password = config.ES_PASSWORD
        )

        # Initialize retriever and LLM
        retriever = CustomRetriever(es_client, sgns_model, vocab_to_idx, config)
        llm = Ollama(model='aya',base_url="http://127.0.0.1:11434/", temperature=0)

        # Define prompt template
        template = """
        از اسناد زیر برای پاسخ به سؤال داده شده استفاده کنید. یک یا چند سند ممکن است حاوی پاسخ واقعی باشد. اگر اطلاعات دقیقی برای پاسخ به سؤال وجود ندارد، فقط بگویید نمی دانید.

        اسناد:
        {context}

        سوال:
        {question}

        پاسخ مفید به فارسی (Farsi):"""
        prompt = PromptTemplate.from_template(template)

        # Build RAG chain
        rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

    # Chatbot UI
    if 'generated' not in st.session_state:
        st.session_state['generated'] = []
    if 'user_input' not in st.session_state:
        st.session_state['user_input'] = ''

    def get_text():
        input_text = st.text_input("You: ", st.session_state['user_input'], key="input")
        return input_text

    user_input = get_text()

    if user_input:
        with st.spinner("Generating response..."):
            response = ''
            for chunk in rag_chain.stream(user_input):
                response += chunk
            st.session_state['generated'].append(response)
            st.session_state['user_input'] = ''

    if st.session_state['generated']:
        for i in range(len(st.session_state['generated']) - 1, -1, -1):
            st.write(f"Bot: {st.session_state['generated'][i]}")

if __name__ == "__main__":
    main()