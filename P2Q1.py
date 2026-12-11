import streamlit as st
from langchain_ollama import ChatOllama
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup

def extract_text(uploaded_file):
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    elif file_name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    elif file_name.endswith(".docx"):
        doc = Document(uploaded_file)
        paragraphs = [p.text for p in doc.paragraphs]
        return "\n".join(paragraphs)

    elif file_name.endswith((".html", ".htm")):
        soup = BeautifulSoup(uploaded_file.read(), "html.parser")
        return soup.get_text(separator="\n")

    return ""

# Q1
# Initialize the local open-source LLM 
llm = ChatOllama(
    model="gemma4",
    temperature=0
)

# Build the Streamlit UI 
st.title("Input to AI")

question = st.text_input("Enter your question:")

uploaded_file = st.file_uploader(
    "Upload attachment:",
    type=["txt", "pdf", "docx", "html", "htm"]
)

# Run LLM when the user clicks Submit
if st.button("Submit"):
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        context = extract_text(uploaded_file) if uploaded_file is not None else ""

        if context.strip():
            prompt = (
                "Use the following document context to answer the user's question.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {question}"
            )
        else:
            prompt = (
                "The context is empty. Answer the following question directly.\n\n"
                f"Question: {question}"
            )

        with st.spinner("Generating response with Gemma 4..."):
            ai_msg = llm.invoke(prompt)

        st.header("AI Response:")
        st.write(ai_msg.content)
