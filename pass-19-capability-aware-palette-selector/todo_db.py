"""Unified todo database module with SQLite persistence and task management."""

from __future__ import annotations

import sqlite3
import logging
from typing import Optional, List, Dict, Any

# --------------------------------------------------------------------------- #
# Module-level constants
# --------------------------------------------------------------------------- #
DB_PATH = "tasks.db"
PRIORITY_LEVELS = ["low", "medium", "high"]
LOGGER_NAME = "todo_db"

# --------------------------------------------------------------------------- #
# Logging configuration
# --------------------------------------------------------------------------- #
logger = logging.getLogger(LOGGER_NAME)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt="%(asctime)s %(name)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# --------------------------------------------------------------------------- #
# Singleton database holder
# --------------------------------------------------------------------------- #
_db: Optional["TodoDB"] = None  # type: ignore


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def init_db(db_path: str = DB_PATH) -> "TodoDB":
    """
    Initialize the SQLite database, creating the tasks table if necessary,
    and return the singleton ``TodoDB`` instance.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        The initialized ``TodoDB`` instance.

    Raises:
        RuntimeError: If the database could not be initialized.
    """
    global _db
    if _db is not None:
        logger.debug("Database already initialized; returning existing instance.")
        return _db

    _db = TodoDB(db_path)
    _db.init_db()
    logger.info("Database initialized at %s", db_path)
    return _db


def add_task(
    description: str,
    priority: str,
    due_date: str,
    category: str,
) -> int:
    """
    Insert a new task into the database.

    The function validates the priority against allowed levels,
    ensures the description is non-empty, and stores the task
    using the underlying ``TodoDB`` singleton.

    Args:
        description: Human-readable description of the task.
        priority: One of ``low``, ``medium``, or ``high``.
        due_date: Date string (e.g., ``YYYY-MM-DD``) or empty.
        category: Optional categorisation tag.

    Returns:
        The auto-generated integer primary key of the newly inserted row.

    Raises:
        ValueError: If ``description`` is empty or ``priority`` is invalid.
        RuntimeError: If the database has not been initialized.
    """
    if description.strip() == "":
        raise ValueError("Task description cannot be empty.")
    if priority not in PRIORITY_LEVELS:
        raise ValueError(
            f"Invalid priority '{priority}'. Must be one of {PRIORITY_LEVELS}."
        )
    if _db is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    task_id = _db.add_task(description, priority, due_date, category)
    logger.debug("Added task %d: %s (%s)", task_id, description, priority)
    return task_id


def list_tasks(filter_priority: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieve all tasks, optionally filtered by priority.

    The results are returned as a list of dictionaries, each containing
    the task attributes. If ``filter_priority`` is provided, only tasks
    matching that priority are returned.

    Args:
        filter_priority: Optional priority filter (e.g., ``"high"``).

    Returns:
        List of task dictionaries.

    Raises:
        RuntimeError: If the database has not been initialized.
    """
    if _db is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    tasks = _db.list_tasks(filter_priority)
    logger.debug("Listed %d tasks (filter=%s)", len(tasks), filter_priority)
    return tasks


def complete_task(task_id: int) -> None:
    """
    Mark a task as completed.

    The function verifies that the task exists before updating the
    ``completed`` flag. If the task does not exist, a ``ValueError`` is raised.

    Args:
        task_id: The primary key of the task to mark as completed.

    Raises:
        ValueError: If the task does not exist.
        RuntimeError: If the database has not been initialized.
    """
    if _db is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    if not _db.task_exists(task_id):
        raise ValueError(f"No task with id {task_id}.")
    _db.complete_task(task_id)
    logger.info("Task %d marked as completed.", task_id)


def delete_task(task_id: int) -> None:
    """
    Delete a task from the database.

    The function checks for the existence of the task before deletion
    to avoid silent failures.

    Args:
        task_id: The primary key of the task to delete.

    Raises:
        ValueError: If the task does not exist.
        RuntimeError: If the database has not been initialized.
    """
    if _db is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    if not _db.task_exists(task_id):
        raise ValueError(f"No task with id {task_id}.")
    _db.delete_task(task_id)
    logger.info("Task %d deleted.", task_id)


def search_tasks(query: str) -> List[Dict[str, Any]]:
    """
    Search tasks by description using a case-insensitive LIKE pattern.

    Args:
        query: Substring to search for within task descriptions.

    Returns:
        List of matching task dictionaries.

    Raises:
        RuntimeError: If the database has not been initialized.
    """
    if _db is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    if not query.strip():
        raise ValueError("Search query cannot be empty.")
    results = _db.search_tasks(query)
    logger.debug("Search for '%s' returned %d tasks.", query, len(results))
    return results


# --------------------------------------------------------------------------- #
# Database layer
# --------------------------------------------------------------------------- #
class TodoDB:
    """
    Encapsulates all SQLite interactions for managing todo tasks.
    """

    def __init__(self, db_path: str = DB_PATH) -> None:
        """
        Open a connection to the SQLite database and configure the cursor.

        The connection is configured to not enforce thread restrictions,
        which allows the instance to be shared across threads if needed.
        """
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row  # Enable column access by name
        self.cursor = self.conn.cursor()
        logger.debug("Opened SQLite connection to %s", db_path)

    # ------------------------------------------------------------------- #
    # Schema management
    # ------------------------------------------------------------------- #
    def init_db(self) -> None:
        """
        Create the ``tasks`` table if it does not already exist.
        The schema includes fields for description, priority, due date,
        category, and a completed flag.
        """
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            description TEXT NOT NULL,
            priority TEXT NOT NULL,
            due_date TEXT,
            category TEXT,
            completed INTEGER NOT NULL DEFAULT 0
        );
        """
        self.cursor.execute(create_table_sql)
        self.conn.commit()
        # Optional: create an index on priority for faster filtering
        self.cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_tasks_priority ON tasks (priority);"
        )
        self.conn.commit()
        logger.info("Ensured database schema is up-to-date.")

    # ------------------------------------------------------------------- #
    # CRUD operations
    # ------------------------------------------------------------------- #
    def add_task(
        self, description: str, priority: str, due_date: str, category: str
    ) -> int:
        """
        Insert a new task row and return its generated ``id``.
        """
        sql = """
        INSERT INTO tasks (description, priority, due_date, category)
        VALUES (?, ?, ?, ?);
        """
        self.cursor.execute(
            sql, (description, priority, due_date, category)
        )
        self.conn.commit()
        task_id = self.cursor.lastrowid
        logger.debug(
            "Inserted task %d with description '%s'.", task_id, description
        )
        return task_id

    def list_tasks(self, filter_priority: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Retrieve all tasks, optionally filtered by priority.
        Results are returned as dictionaries mapping column names to values.
        """
        base_query = """
        SELECT id, description, priority, due_date, category, completed
        FROM tasks
        """
        params: List[Any] = []
        if filter_priority is not None:
            base_query += " WHERE priority = ?"
            params.append(filter_priority)
        base_query += " ORDER BY id ASC;"
        self.cursor.execute(base_query, params)
        rows = self.cursor.fetchall()
        tasks = [dict(row) for row in rows]
        logger.debug("Fetched %d tasks from DB.", len(tasks))
        return tasks

    def complete_task(self, task_id: int) -> None:
        """
        Set the ``completed`` flag to 1 for the given task.
        """
        sql = "UPDATE tasks SET completed = 1 WHERE id = ?;"
        self.cursor.execute(sql, (task_id,))
        self.conn.commit()
        logger.debug("Marked task %d as completed.", task_id)

    def delete_task(self, task_id: int) -> None:
        """
        Delete the task with the specified ``id``.
        """
        sql = "DELETE FROM tasks WHERE id = ?;"
        self.cursor.execute(sql, (task_id,))
        self.conn.commit()
        logger.debug("Deleted task %d from DB.", task_id)

    def search_tasks(self, query: str) -> List[Dict[str, Any]]:
        """
        Perform a case-insensitive search on the ``description`` column.
        """
        pattern = f"%{query}%"
        sql = """
        SELECT id, description, priority, due_date, category, completed
        FROM tasks
        WHERE description LIKE ?;
        """
        self.cursor.execute(sql, (pattern,))
        rows = self.cursor.fetchall()
        results = [dict(row) for row in rows]
        logger.debug("Search query '%s' matched %d tasks.", query, len(results))
        return results

    # ------------------------------------------------------------------- #
    # Helper utilities
    # ------------------------------------------------------------------- #
    def task_exists(self, task_id: int) -> bool:
        """
        Check whether a task with the given ``id`` exists.
        """
        sql = "SELECT 1 FROM tasks WHERE id = ? LIMIT 1;"
        self.cursor.execute(sql, (task_id,))
        return self.cursor.fetchone() is not None

    def close(self) -> None:
        """
        Close the SQLite connection. This method is optional but may be
        useful in long-running applications.
        """
        self.conn.close()
        logger.debug("Closed SQLite connection.")


# --------------------------------------------------------------------------- #
# Simple data model for external consumption
# --------------------------------------------------------------------------- #
class Task:
    """
    Plain-old-Python-object representing a todo item.
    """

    def __init__(
        self,
        task_id: int,
        description: str,
        priority: str,
        due_date: str,
        category: str,
        completed: bool,
    ) -> None:
        self.id = task_id
        self.description = description
        self.priority = priority
        self.due_date = due_date
        self.category = category
        self.completed = completed

    def to_dict(self) -> Dict[str, Any]:
        """
        Return a dictionary representation suitable for JSON serialisation.
        """
        return {
            "id": self.id,
            "description": self.description,
            "priority": self.priority,
            "due_date": self.due_date,
            "category": self.category,
            "completed": self.completed,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Task":
        """
        Construct a ``Task`` instance from a dictionary.
        Missing keys are filled with default values.
        """
        return Task(
            task_id=data.get("id", 0),
            description=data.get("description", ""),
            priority=data.get("priority", "low"),
            due_date=data.get("due_date", ""),
            category=data.get("category", ""),
            completed=bool(data.get("completed", False)),
        )


# End of file.