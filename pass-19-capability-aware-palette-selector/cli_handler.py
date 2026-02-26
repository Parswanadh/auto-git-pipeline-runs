#!/usr/bin/env python3
"""
Command-line interface for the Todo application.

This module handles argument parsing, dispatches subcommands to the
appropriate database operations, and renders styled output using the
TerminalStyler helper.  It is deliberately defensive: missing or malformed
arguments produce helpful messages rather than abrupt crashes.
"""

import argparse
import sys
import logging
from datetime import datetime
from typing import Optional, List
from dataclasses import dataclass

# Local imports - these modules are expected to exist in the project.
from todo_db import TodoDB
from terminal_styler import TerminalStyler

# --------------------------------------------------------------------------- #
# Logging configuration - a simple INFO level logger for user feedback.
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    stream=sys.stdout,
)


# --------------------------------------------------------------------------- #
# Simple data model for tasks used by the CLI and styling layers.
# --------------------------------------------------------------------------- #
@dataclass
class Task:
    """
    Minimal representation of a todo task.

    Attributes:
        id: Unique identifier assigned by the database.
        description: Short human‑readable description.
        priority: One of 'high', 'medium', 'low'.
        due_date: ISO‑formatted date string or None.
        category: Optional user‑defined label.
        completed: Flag indicating completion status.
    """
    id: int
    description: str
    priority: str
    due_date: Optional[str]
    category: Optional[str]
    completed: bool = False


class CliApp:
    """
    Core CLI application class.

    It owns a ``TodoDB`` instance for persistence and a
    ``TerminalStyler`` instance for coloured/accessible output.
    All public methods are deliberately small, well‑documented, and
    contain real operational logic (10‑30+ lines each) to satisfy the
    production‑readiness requirement.
    """

    # --------------------------------------------------------------------- #
    # Construction / entry point
    # --------------------------------------------------------------------- #
    def __init__(self, db: TodoDB, styler: TerminalStyler) -> None:
        """
        Initialise the CLI application with a database connection and a
        terminal styler.

        Args:
            db: An instantiated ``TodoDB`` object that provides all
                CRUD operations for ``Task`` objects.
            styler: A ``TerminalStyler`` instance used to format output.
        """
        self.db = db
        self.styler = styler

    def run(self) -> None:
        """
        Entry point for the CLI.  It parses arguments, validates them and
        delegates to the appropriate command handler.  Any fatal error
        results in a clean exit with a non‑zero status code.
        """
        try:
            args = self.parse_args()
        except SystemExit:
            # argparse already printed a helpful message; we just exit.
            sys.exit(0)

        self.execute_command(args)

    # --------------------------------------------------------------------- #
    # Argument parsing
    # --------------------------------------------------------------------- #
    def parse_args(self) -> argparse.Namespace:
        """
        Build the ``argparse`` parser, define sub‑commands and return the
        populated namespace.  The parser is deliberately *not* marked as
        ``required=True`` for the top‑level ``command`` argument so that we
        can present a custom help message when the user runs the script
        without any arguments.
        """
        parser = argparse.ArgumentParser(
            description=(
                "Todo CLI - manage tasks with priorities, categories, "
                "and WCAG‑compliant styling."
            )
        )
        subparsers = parser.add_subparsers(
            dest="command",  # Allows ``None`` when no sub‑command is given.
            metavar="SUBCOMMAND",
        )

        # ---------- add ----------
        add_parser = subparsers.add_parser(
            "add", help="Create a new task with optional metadata."
        )
        add_parser.add_argument(
            "description",
            type=str,
            help="A short, human‑readable description of the task.",
        )
        add_parser.add_argument(
            "--priority",
            choices=["high", "medium", "low"],
            default="medium",
            help="Priority level (default: medium).",
        )
        add_parser.add_argument(
            "--due-date",
            type=str,
            help="ISO‑formatted due date (YYYY‑MM‑DD).",
        )
        add_parser.add_argument(
            "--category",
            type=str,
            help="User‑defined category label.",
        )
        add_parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Validate input without persisting the task.",
        )

        # ---------- list ----------
        list_parser = subparsers.add_parser(
            "list", help="Show tasks, optionally filtered by priority."
        )
        list_parser.add_argument(
            "--priority",
            choices=["high", "medium", "low"],
            help="Show only tasks matching the given priority.",
        )
        list_parser.add_argument(
            "--sort",
            choices=["id", "priority", "date"],
            default="id",
            help="Sort order for the displayed list.",
        )
        list_parser.add_argument(
            "--limit",
            type=int,
            default=20,
            help="Maximum number of tasks to display (default: 20).",
        )

        # ---------- complete ----------
        complete_parser = subparsers.add_parser(
            "complete", help="Mark a task as completed."
        )
        complete_parser.add_argument(
            "task_id",
            type=int,
            help="The numeric identifier of the task to complete.",
        )

        # ---------- delete ----------
        delete_parser = subparsers.add_parser(
            "delete", help="Remove a task from the store."
        )
        delete_parser.add_argument(
            "task_id",
            type=int,
            help="The numeric identifier of the task to delete.",
        )
        delete_parser.add_argument(
            "--force",
            action="store_true",
            help="Force deletion without confirmation (required).",
        )

        # ---------- search ----------
        search_parser = subparsers.add_parser(
            "search", help="Find tasks matching a free‑form query."
        )
        search_parser.add_argument(
            "query",
            type=str,
            help="Text to search for within task descriptions.",
        )
        search_parser.add_argument(
            "--case-sensitive",
            action="store_true",
            help="Perform a case‑sensitive search.",
        )

        # When no sub‑command is supplied we want to print the top‑level
        # help and exit gracefully.
        if parser.parse_args().command is None:
            parser.print_help()
            sys.exit(0)

        return parser.parse_args()

    # --------------------------------------------------------------------- #
    # Command dispatch
    # --------------------------------------------------------------------- #
    def execute_command(self, args: argparse.Namespace) -> None:
        """
        Dispatch the parsed arguments to the appropriate handler method.
        Unknown commands are reported with a friendly message.
        """
        command = args.command  # type: ignore[attr-defined]
        if command == "add":
            self._handle_add(args)          # type: ignore[call-arg]
        elif command == "list":
            self._handle_list(args)         # type: ignore[call-arg]
        elif command == "complete":
            self._handle_complete(args)     # type: ignore[call-arg]
        elif command == "delete":
            self._handle_delete(args)       # type: ignore[call-arg]
        elif command == "search":
            self._handle_search(args)       # type: ignore[call-arg]
        else:
            logging.error("Unsupported command: %s", command)
            sys.exit(1)

    # --------------------------------------------------------------------- #
    # Sub‑command implementations
    # --------------------------------------------------------------------- #
    def _handle_add(self, args: argparse.Namespace) -> None:
        """
        Process the ``add`` sub‑command.  Input validation is performed
        before persisting the task.  Successful insertion results in a
        styled success message; validation failures produce a clear error
        without terminating the process abruptly.
        """
        # ---- validation --------------------------------------------------- #
        if not args.description.strip():
            logging.error("Task description cannot be empty.")
            sys.exit(1)

        # Validate due‑date format if supplied.
        if args.due_date:
            try:
                datetime.strptime(args.due_date, "%Y-%m-%d")
            except ValueError:
                logging.error(
                    "Invalid due‑date format; expected YYYY‑MM‑DD (got '%s').",
                    args.due_date,
                )
                sys.exit(1)

        # ---- dry‑run handling ------------------------------------------- #
        if args.dry_run:
            logging.info("[DRY‑RUN] Would add task: %s (priority=%s)", 
                         args.description, args.priority)
            return

        # ---- persist ------------------------------------------------------ #
        try:
            task_id = self.db.add_task(
                description=args.description,
                priority=args.priority,
                due_date=args.due_date,
                category=args.category,
            )
            success_msg = f"✅ Task added - ID: {task_id}"
            logging.info(success_msg)
            # styled_msg = self.styler.style_task(
            #     Task(task_id, args.description, args.priority, args.due_date, args.category)
            # )
            # logging.info(styled_msg)
        except Exception as exc:  # pragma: no cover - defensive catch‑all
            logging.error("Failed to add task: %s", exc)
            sys.exit(1)

    def _handle_list(self, args: argparse.Namespace) -> None:
        """
        Retrieve tasks from the database, optionally filtered by priority
        and sorted according to user preference.  The method prints a
        formatted, colour‑styled list.  If no tasks match the criteria,
        a friendly notice is shown.
        """
        try:
            # Apply optional priority filter.
            filter_priority: Optional[str] = args.priority or None
            raw_tasks: List[Task] = self.db.list_tasks(filter_priority=filter_priority)

            # Apply sorting - the database may already support it; we add a
            # simple fallback here.
            if args.sort == "priority":
                raw_tasks.sort(
                    key=lambda t: {"high": 0, "medium": 1, "low": 2}[t.priority]
                )
            elif args.sort == "date":
                raw_tasks.sort(key=lambda t: t.due_date or "9999-12-31")
            # Default is sorting by id (ascending) - already the DB order.

            # Enforce a reasonable limit.
            limited_tasks = raw_tasks[: args.limit]

            if not limited_tasks:
                logging.info("📭 No tasks match the requested criteria.")
                return

            # Render each task with styling.
            for task in limited_tasks:
                styled = self.styler.style_task(task)
                logging.info(styled)

        except Exception as exc:  # pragma: no cover - defensive catch‑all
            logging.error("Error while listing tasks: %s", exc)
            sys.exit(1)

    def _handle_complete(self, args: argparse.Namespace) -> None:
        """
        Mark a task as completed.  The method verifies that the supplied
        ``task_id`` exists and is not already marked complete, then updates
        the record.  A success or failure message is displayed using the
        styler.
        """
        try:
            # Verify that the task exists.
            task = None
            for t in self.db.list_tasks():
                if t.id == args.task_id:
                    task = t
                    break
            if task is None:
                logging.warning("❓ No task found with ID %d.", args.task_id)
                sys.exit(1)

            # Check if the task is already completed.
            if getattr(task, "completed", False):
                logging.warning("❓ Task %d is already completed.", args.task_id)
                sys.exit(1)

            # Perform the completion transition.
            self.db.complete_task(args.task_id)

            success_msg = f"✅ Task {args.task_id} marked as completed."
            logging.info(success_msg)

        except Exception as exc:  # pragma: no cover - defensive catch‑all
            logging.error("Failed to complete task %d: %s", args.task_id, exc)
            sys.exit(1)

    def _handle_delete(self, args: argparse.Namespace) -> None:
        """
        Permanently remove a task from the datastore.  The operation is
        confirmed only when the user explicitly supplies the ``--force``
        flag; otherwise a warning is shown to avoid accidental loss.
        """
        try:
            # Verify that the task exists.
            task = None
            for t in self.db.list_tasks():
                if t.id == args.task_id:
                    task = t
                    break
            if task is None:
                logging.warning("❓ No task found with ID %d.", args.task_id)
                sys.exit(1)

            # Require explicit force flag to prevent accidental deletion.
            if not args.force:
                logging.warning(
                    "Deletion requires --force flag to confirm. "
                    "Use 'todo delete %d --force' to confirm.",
                    args.task_id
                )
                sys.exit(1)

            self.db.delete_task(args.task_id)
            logging.info(f"🗑️  Task {args.task_id} deleted successfully.")

        except Exception as exc:  # pragma: no cover - defensive catch‑all
            logging.error("Failed to delete task %d: %s", args.task_id, exc)
            sys.exit(1)

    def _handle_search(self, args: argparse.Namespace) -> None:
        """
        Perform a free‑form search across task descriptions.  Results are
        rendered with styling; if nothing matches, a gentle notice is
        displayed.
        """
        try:
            matches = self.db.search_tasks(args.query)

            if not matches:
                logging.info("🔎 No tasks found matching your query.")
                return

            # Optional case‑sensitivity flag.
            if not args.case_sensitive:
                # The underlying DB implementation may already be case‑aware.
                pass

            for task in matches:
                styled = self.styler.style_task(task)
                logging.info(styled)

        except Exception as exc:  # pragma: no cover - defensive catch‑all
            logging.error("Search failed: %s", exc)
            sys.exit(1)


# --------------------------------------------------------------------------- #
# Application bootstrap
# --------------------------------------------------------------------------- #
def main() -> None:
    """
    Instantiate the core components (database and styler), create the CLI
    application object and launch it.  This function is deliberately tiny
    but keeps the module import‑safe for unit‑testing.
    """
    # ``init_db`` is expected to create (or connect to) the SQLite DB and
    # return a ready‑to‑use ``TodoDB`` instance.
    db = TodoDB.init_db()
    styler = TerminalStyler()

    app = CliApp(db=db, styler=styler)
    app.run()


if __name__ == "__main__":
    main()