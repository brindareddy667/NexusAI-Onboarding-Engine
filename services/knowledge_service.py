import os

from werkzeug.utils import secure_filename

from database.db import get_connection


UPLOAD_FOLDER = "uploads/knowledge_base"


os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)


def upload_document(company_id, file):

    filename = secure_filename(file.filename)

    conn = get_connection()

    existing = conn.execute(
        """
        SELECT id
        FROM documents
        WHERE company_id = ?
        AND file_name = ?
        """,
        (
            company_id,
            filename
        )
    ).fetchone()

    if existing:

        conn.close()
        return False

    save_path = os.path.join(
        UPLOAD_FOLDER,
        filename
    )

    file.save(save_path)

    conn.execute(
        """
        INSERT INTO documents
        (
            company_id,
            file_name,
            file_path
        )
        VALUES (?, ?, ?)
        """,
        (
            company_id,
            filename,
            save_path
        )
    )

    conn.commit()
    conn.close()

    return True


def get_documents(company_id):

    conn = get_connection()

    documents = conn.execute(
        """
        SELECT *
        FROM documents
        WHERE company_id = ?
        ORDER BY uploaded_at DESC
        """,
        (company_id,)
    ).fetchall()

    conn.close()

    return documents


def delete_document(document_id):

    conn = get_connection()

    doc = conn.execute(
        """
        SELECT *
        FROM documents
        WHERE id = ?
        """,
        (document_id,)
    ).fetchone()

    if doc:

        if os.path.exists(
            doc["file_path"]
        ):
            os.remove(
                doc["file_path"]
            )

        conn.execute(
            """
            DELETE FROM documents
            WHERE id = ?
            """,
            (document_id,)
        )

        conn.commit()

    conn.close()


def get_document_by_id(document_id):

    conn = get_connection()

    document = conn.execute(

        """
        SELECT *
        FROM documents
        WHERE id=?
        """,

        (document_id,)

    ).fetchone()

    conn.close()

    return document

def get_latest_document(company_id):

    conn = get_connection()

    document = conn.execute(
        """
        SELECT *
        FROM documents
        WHERE company_id = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (company_id,)
    ).fetchone()

    conn.close()

    return document