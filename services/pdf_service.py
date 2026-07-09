from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def load_pdf(pdf_path):
    """
    Loads a PDF and returns LangChain Document objects.
    """

    loader = PyPDFLoader(pdf_path)

    return loader.load()


def split_documents(documents):
    """
    Splits documents into smaller chunks.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    return splitter.split_documents(documents)


def load_and_split(pdf_path, metadata=None):
    """
    Reads a PDF, splits it into chunks
    and attaches metadata to every chunk.
    """

    docs = load_pdf(pdf_path)

    chunks = split_documents(docs)

    if metadata:

        for chunk in chunks:

            chunk.metadata.update(metadata)

    return chunks