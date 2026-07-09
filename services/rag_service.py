from langchain_chroma import Chroma

from services.embedding_service import get_embeddings
from services.pdf_service import load_and_split


VECTOR_DB_PATH = "vector_store"


def get_vector_db():

    return Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=get_embeddings()
    )


def clear_vector_store():

    vectordb = get_vector_db()

    try:
        vectordb.delete_collection()
    except:
        pass


def index_pdf(document):

    vectordb = get_vector_db()

    chunks = load_and_split(

        document["file_path"],

        metadata={

            "document_id": document["id"],

            "filename": document["file_name"],

            "company_id": document["company_id"]

        }

    )

    vectordb.add_documents(chunks)

    print(f"Indexed {len(chunks)} chunks.")

    return len(chunks)


def search_documents(query, company_id=None, k=8):

    vectordb = get_vector_db()

    if company_id:

        return vectordb.similarity_search(
            query,
            k=k,
            filter={
                "company_id": company_id
            }
        )

    return vectordb.similarity_search(
        query,
        k=k
    )

def search_document(document_id, query, k=4):

    vectordb = get_vector_db()

    return vectordb.similarity_search(
        query,
        k=k,
        filter={
            "document_id": document_id
        }
    )

def get_context(

    query,

    company_id,

    k=6

):

    docs = search_documents(

        query,

        company_id,

        k

    )

    return "\n\n".join(

        doc.page_content

        for doc in docs

    )

def retrieve_chunks(query, k=8):

    results = search_documents(
        query,
        k=k
    )

    seen = set()
    chunks = []

    for doc in results:

        if doc.page_content not in seen:

            seen.add(doc.page_content)
            chunks.append(doc.page_content)

    return chunks