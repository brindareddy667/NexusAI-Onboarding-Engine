from langchain_community.document_loaders import PyPDFLoader


def extract_resume_text(pdf_path):

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    text = "\n".join(
        page.page_content
        for page in documents
    )

    return text