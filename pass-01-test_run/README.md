# Simple Python CLI Todo List App
=====================================

## Description
---------------

This project is a simple implementation of a command-line interface (CLI) todo list app built using only the Python standard library. The app utilizes the Adaptive Data Structure Selection (AutoDS) approach to efficiently manage todo list data.

## Installation
---------------

To install and run the app, follow these steps:

1. Clone the repository: `git clone https://github.com/your-username/todo-list-app.git`
2. Navigate to the project directory: `cd todo-list-app`
3. Run the app: `python todo_list.py`

## Usage
-----

The app provides the following commands:

* `add <task>`: Add a new task to the todo list
* `list`: Display all tasks in the todo list
* `done <task_number>`: Mark a task as completed
* `delete <task_number>`: Remove a task from the todo list
* `help`: Display usage instructions

## Examples
---------

### Adding a new task

```bash
$ python todo_list.py add "Buy milk"
Task added successfully!
```

### Listing all tasks

```bash
$ python todo_list.py list
1. Buy milk
2. Walk the dog
```

### Marking a task as completed

```bash
$ python todo_list.py done 1
Task marked as completed!
```

### Deleting a task

```bash
$ python todo_list.py delete 2
Task deleted successfully!
```

Note: Replace `your-username` with your actual GitHub username. Make sure to run the app in the project directory where the `todo_list.py` file is located.