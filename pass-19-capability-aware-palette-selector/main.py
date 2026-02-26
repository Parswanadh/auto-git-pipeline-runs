#!/usr/bin/env python3
"""
Todo CLI Application Entry Point.

This module sets up the command-line interface, parses user input,
initializes required components (database, terminal styling, CLI handler),
and dispatches commands to the appropriate handler methods.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any, Dict, List, Optional

# ----------------------------------------------------------------------
# External Dependencies
# ----------------------------------------------------------------------
try:
    import todo_db
except Exception as exc:  # pragma: no cover
    logging.error("Failed to import todo_db: %s", exc)
    sys.exit(1)

try:
    import cli_handler
except Exception as exc:  # pragma: no cover
    logging.error("Failed to import cli_handler: %s", exc)
    sys.exit(1)

try:
    import terminal_styler
except Exception as exc:  # pragma: no cover
    logging.error("Failed to import terminal_styler: %s", exc)
    sys.exit(1)

# ----------------------------------------------------------------------
# Logging Configuration
# ----------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------


def initialize_database() -> todo_db.TodoDB:
    """
    Initialize the underlyingTodo database.

    Returns:
        todo_db.TodoDB: An instance of the database wrapper.
    """
    try:
        db = todo_db.init_db()
        logger.debug("Database initialized successfully.")
        return db
    except Exception as exc:  # pragma: no cover
        logger.exception("Database initialization failed: %s", exc)
        raise


def create_terminal_styler() -> terminal_styler.TerminalStyler:
    """
    Create and return a configured TerminalStyler instance.

    Returns:
        terminal_styler.TerminalStyler: Styling utility for terminal output.
    """
    try:
        styler = terminal_styler.TerminalStyler()
        logger.debug("Terminal styler created.")
        return styler
    except Exception as exc:  # pragma: no cover
        logger.exception("Failed to create terminal styler: %s", exc)
        raise


def build_cli_app(db: todo_db.TodoDB, styler: terminal_styler.TerminalStyler) -> cli_handler.CliApp:
    """
    Construct the CLI application wrapper.

    Args:
        db: The initialized database instance.
        styler: The terminal styler instance.

    Returns:
        cli_handler.CliApp: The fully configured CLI application.
    """
    try:
        cli_app = cli_handler.CliApp(db, styler)
        logger.debug("CLI application instantiated.")
        return cli_app
    except Exception as exc:  # pragma: no cover
        logger.exception("Failed to instantiate CLI app: %s", exc)
        raise


def setup_argument_parser() -> argparse.ArgumentParser:
    """
    Configure and return the top-level argument parser with sub-commands.

    Returns:
        argparse.ArgumentParser: Parsley for command-line arguments.
    """
    parser = argparse.ArgumentParser(
        prog="todo",
        description="A simple terminal-based todo list manager.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Use 'todo <command> -h' for command-specific help.\n"
            "Example: todo add \"Buy milk\"\n"
            "Example: todo list"
        ),
    )

    # ------------------------------------------------------------------
    # Sub-parser definitions
    # ------------------------------------------------------------------
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        help="Available commands",
    )

    # ---- add ---------------------------------------------------------
    parser_add = subparsers.add_parser(
        "add",
        help="Add a new todo item.",
        description="Adds a new todo item with the given description.",
    )
    parser_add.add_argument(
        "task",
        nargs="+",
        help="Description of the todo item to add.",
    )

    # ---- list --------------------------------------------------------
    parser_list = subparsers.add_parser(
        "list",
        help="List all todo items.",
        description="Prints all todo items currently stored.",
    )

    # ---- complete ----------------------------------------------------
    parser_complete = subparsers.add_parser(
        "complete",
        help="Mark a todo item as completed.",
        description="Marks the todo with the given ID as completed.",
    )
    parser_complete.add_argument(
        "id",
        type=int,
        help="The numeric identifier of the todo to complete.",
    )

    # ---- delete ------------------------------------------------------
    parser_delete = subparsers.add_parser(
        "delete",
        help="Delete a todo item.",
        description="Removes the todo with the given ID from the list.",
    )
    parser_delete.add_argument(
        "id",
        type=int,
        help="The numeric identifier of the todo to delete.",
    )

    # ---- search ------------------------------------------------------
    parser_search = subparsers.add_parser(
        "search",
        help="Search for todo items matching a query.",
        description="Finds todo items whose description contains the query string.",
    )
    parser_search.add_argument(
        "query",
        help="The search term to look for within todo descriptions.",
    )

    return parser


def dispatch_command(cli_app: cli_handler.CliApp, command: str, args: argparse.Namespace) -> None:
    """
    Route the parsed command to the appropriate CLI handler method.

    Args:
        cli_app: The instantiated CLI application.
        command: The name of the command to execute.
        args: The populated argparse namespace for the command.

    Raises:
        ValueError: If the command is unknown or arguments are invalid.
    """
    try:
        if command == "add":
            # Join the list of task fragments into a single string
            task_description = " ".join(args.task)
            cli_app.add_task(task_description)

        elif command == "list":
            cli_app.list_tasks()

        elif command == "complete":
            cli_app.complete_task(args.id)

        elif command == "delete":
            cli_app.delete_task(args.id)

        elif command == "search":
            cli_app.search_tasks(args.query)

        else:
            raise ValueError(f"Unsupported command: {command}")

    except Exception as exc:  # pragma: no cover
        logger.exception("Error while executing command '%s': %s", command, exc)
        raise


# ----------------------------------------------------------------------
# Main Execution Logic
# ----------------------------------------------------------------------
def main() -> None:
    """
    Entry point for the Todo CLI application.

    This function orchestrates database initialization, CLI app creation,
    argument parsing, and command dispatch. It also provides a top-level
    exception handler to ensure graceful termination on unexpected errors.
    """
    try:
        # Step 1: Initialise required components
        db = initialize_database()
        styler = create_terminal_styler()
        cli_app = build_cli_app(db, styler)

        # Step 2: Build the argument parser and parse user input
        parser = setup_argument_parser()
        args = parser.parse_args()

        # Step 3: Dispatch the command to the appropriate handler
        dispatch_command(cli_app, args.command, args)

        # Provide user feedback
        print("Success: command executed.")

    except KeyboardInterrupt:  # pragma: no cover
        print("\nInterrupted by user. Exiting.")
        sys.exit(0)

    except SystemExit:  # pragma: no cover
        # argparse may call sys.exit() for --help or errors
        raise

    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}")
        sys.exit(1)


# ----------------------------------------------------------------------
# Script Entry Point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    main()