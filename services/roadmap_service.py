from database.db import get_connection

def get_employee_roadmap(employee_id):

    conn = get_connection()

    roadmap = conn.execute(
        """
        SELECT
            tasks.*
        FROM roadmaps
        JOIN tasks
            ON roadmaps.id = tasks.roadmap_id
        WHERE roadmaps.employee_id = ?
        ORDER BY tasks.step_number
        """,
        (employee_id,)
    ).fetchall()

    conn.close()

    return roadmap


def calculate_progress(employee_id):

    conn = get_connection()

    total = conn.execute(
        """
        SELECT COUNT(*)
        FROM tasks
        JOIN roadmaps
        ON tasks.roadmap_id=roadmaps.id
        WHERE roadmaps.employee_id=?
        """,
        (employee_id,)
    ).fetchone()[0]

    completed = conn.execute(
        """
        SELECT COUNT(*)
        FROM tasks
        JOIN roadmaps
        ON tasks.roadmap_id=roadmaps.id
        WHERE roadmaps.employee_id=?
        AND tasks.status='COMPLETED'
        """,
        (employee_id,)
    ).fetchone()[0]

    conn.close()

    if total == 0:
        return 0

    return round((completed / total) * 100)

def complete_task(task_id):

    conn = get_connection()

    # Mark task as completed
    conn.execute(
        """
        UPDATE tasks
        SET
            status='COMPLETED',
            completed_at=CURRENT_TIMESTAMP
        WHERE id=?
        """,
        (task_id,)
    )

    # Find the employee who owns this task
    employee = conn.execute(
        """
        SELECT roadmaps.employee_id
        FROM tasks
        JOIN roadmaps
        ON tasks.roadmap_id = roadmaps.id
        WHERE tasks.id=?
        """,
        (task_id,)
    ).fetchone()

    employee_id = employee["employee_id"]
    print("Employee ID:", employee_id)

    # Count remaining pending tasks
    pending = conn.execute(
        """
        SELECT COUNT(*)
        FROM tasks
        JOIN roadmaps
        ON tasks.roadmap_id = roadmaps.id
        WHERE roadmaps.employee_id=?
        AND tasks.status!='COMPLETED'
        """,
        (employee_id,)
    ).fetchone()[0]

    # If no pending tasks remain, update employee status
    if pending == 0:

        conn.execute(
            """
            UPDATE employees
            SET status='ROADMAP_COMPLETED'
            WHERE id=?
            """,
            (employee_id,)
        )

    conn.commit()

    conn.close()


from database.db import get_connection


def save_roadmap(employee_id, roadmap):

    conn = get_connection()

    cursor = conn.cursor()

    # Create roadmap entry
    cursor.execute(
        """
        INSERT INTO roadmaps(employee_id)
        VALUES(?)
        """,
        (employee_id,)
    )

    roadmap_id = cursor.lastrowid

    # Save each task
    for task in roadmap:

        cursor.execute(
            """
            INSERT INTO tasks
            (
                roadmap_id,
                step_number,
                title,
                description,
                estimated_time,
                reference_name,
                reference_url,
                upload_required
            )
            VALUES
            (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                roadmap_id,
                task["step_number"],
                task["title"],
                task["description"],
                task["estimated_time"],
                task.get("reference_name"),
                task.get("reference_url"),
                int(task["upload_required"])
            )
        )

    conn.commit()
    conn.close()


def roadmap_completed(employee_id):

    conn = get_connection()

    result = conn.execute(
        """
        SELECT
            COUNT(*) AS total,
            SUM(
                CASE
                    WHEN tasks.status='COMPLETED'
                    THEN 1
                    ELSE 0
                END
            ) AS completed
        FROM tasks
        JOIN roadmaps
        ON tasks.roadmap_id = roadmaps.id
        WHERE roadmaps.employee_id=?
        """,
        (employee_id,)
    ).fetchone()

    conn.close()

    if result["total"] == 0:
        return False

    return result["total"] == result["completed"]