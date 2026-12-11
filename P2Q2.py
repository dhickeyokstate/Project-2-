import re
import streamlit as st
from langchain_ollama import ChatOllama
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup

# 1. Helper function to extract text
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

# 2. Helper function to extract candidate snippets for abbreviations
def extract_abbreviation_snippets(text):
    # Clean up line breaks
    clean_text = re.sub(r"\s+", " ", text)
    # Match parenthetical abbreviations
    pattern = re.compile(r"\([A-Z][A-Za-z0-9&/\.\s'-]{1,14}\)")

    snippets = []
    seen = set()
    for match in pattern.finditer(clean_text):
        abbr = match.group(0)
        if abbr not in seen:
            seen.add(abbr)
            start = max(0, match.start() - 100)
            end = min(len(clean_text), match.end() + 20)
            snippets.append(clean_text[start:end].strip())

    return "\n".join(snippets)

# 3. Initialize the local open-source LLM
llm = ChatOllama(
    model="gemma4",
    temperature=0
)

# 4. Build the Streamlit UI
st.title("Input to AI")

mode = st.radio(
    "Select mode:",
    ["General Q&A", "Abbreviation Index"]
)

question = ""
if mode == "General Q&A":
    question = st.text_input("Enter your question:")

uploaded_file = st.file_uploader(
    "Upload attachment:",
    type=["txt", "pdf", "docx", "html", "htm"]
)

# 5. Run the LLM when the user clicks Submit
if st.button("Submit"):
    if mode == "General Q&A":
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

    else:  # Abbreviation Index mode
        if uploaded_file is None:
            st.warning("Please upload an article (PDF, TXT, DOCX, or HTML) first.")
        else:
            raw_text = extract_text(uploaded_file)
            snippets = extract_abbreviation_snippets(raw_text)

            prompt = (
                "You are building an abbreviation index for a scientific article.\n"
                "Below are text excerpts from the article that contain parenthetical terms.\n"
                "Extract ONLY genuine abbreviations and their full terms defined in the text.\n"
                "Ignore author citations, dates, figure/table/equation references, and non-abbreviations.\n"
                "Format each entry strictly as:\n"
                "ABBREVIATION: full term\n\n"
                "Output one entry per line with no bullet points, no numbering, and no extra commentary.\n\n"
                f"Excerpts:\n{snippets}"
            )

            with st.spinner("Extracting abbreviation index with Gemma 4..."):
                ai_msg = llm.invoke(prompt)

            st.header("AI Response:")
            st.text(ai_msg.content)
