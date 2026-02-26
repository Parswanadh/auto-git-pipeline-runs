# todo-cli

A lightweight command-line todo manager that stores tasks in SQLite, supports priorities, due dates, categories, and provides colored, accessible terminal output.

---

## Features

- Add new tasks with priority, due date, and optional category.  
- List, complete, delete, and search tasks with filtering options.  
- Color-coded, WCAG-compliant terminal display that adapts to terminal capabilities.

## Architecture

The application consists of four main modules: `main.py` provides the CLI entry point and argument parsing; `todo_db.py` encapsulates SQLite interactions; `cli_handler.py` maps parsed arguments to database actions; and `terminal_styler.py` along with `wcag_contrast_ratio.py` selects ANSI colors based on terminal capabilities and contrast calculations. Data flows from the CLI parser through the handler to the database layer, and results are rendered via the styler before output.

## Installation

```bash
git clone https://github.com/yourusername/todo-cli.git
cd todo-cli
pip install -r requirements.txt
```

## Usage

### Python API

```python
from todo_cli.main import TodoApp
app = TodoApp()
app.add_task("Write README", priority="high", due="2025-01-02")
print(app.list_tasks())
```

### CLI

```bash
python main.py --help
python main.py add "Write README" --priority high --due 2025-01-02 --category work
```

## File Overview

| File | Description |
|------|-------------|
| `main.py` | Entry point that parses arguments and launches the application. |
| `todo_db.py` | Provides a thin SQLite abstraction for creating, querying, updating, and deleting tasks. |
| `cli_handler.py` | Translates command-line options into calls to the database layer. |
| `terminal_styler.py` | Applies color and formatting to terminal output based on capability detection. |
| `wcag_contrast_ratio.py` | Computes WCAG-compliant contrast ratios to choose optimal ANSI colors. |
| `requirements.txt` | Lists Python dependencies (`sqlite3`, `colorama`, `wcag-calculator`). |
| `README.md` | This documentation file. |

## Data Storage

Tasks are stored in a SQLite database file named `tasks.db`. The `tasks` table contains columns `id INTEGER PRIMARY KEY`, `title TEXT NOT NULL`, `priority TEXT CHECK(priority IN ('low','medium','high'))`, `due_date TEXT`, `category TEXT`, `completed INTEGER DEFAULT 0`, and `created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP`.

## Configuration

No external configuration is required; all settings are derived from command-line arguments or defaults.

## Limitations

- The color selection logic currently supports only ANSI 8-color terminals; future work may extend to 256-color and true-color terminals.  
- Due-date parsing is basic and does not validate natural-language formats.

## License

MIT
MIT