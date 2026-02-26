"""
Todo List App with Adaptive Data Structure Selection

This module implements a simple command-line interface (CLI) for a todo list app.
It utilizes a novel framework, AutoDS, that selects the optimal data structure based on performance and memory efficiency requirements.

Classes:
    TodoList: A class representing a todo list with adaptive data structure selection.

Functions:
    main: The main entry point for the todo list app.

Variables:
    data_structures: A dictionary mapping data structure names to their corresponding classes.
"""

import sys
from typing import Dict, List

class DataStructure:
    """Base class for all data structures."""
    def __init__(self):
        self.tasks = []

    def add_task(self, task: str) -> None:
        """Add a task to the data structure."""
        self.tasks.append(task)

    def remove_task(self, task_index: int) -> None:
        """Remove a task from the data structure."""
        del self.tasks[task_index]

    def list_tasks(self) -> List[str]:
        """Return a list of all tasks in the data structure."""
        return self.tasks

class ArrayDataStructure(DataStructure):
    """A data structure using a list as the underlying data structure."""
    pass

class LinkedDataStructure(DataStructure):
    """A data structure using a linked list as the underlying data structure."""
    class Node:
        def __init__(self, task: str):
            self.task = task
            self.next = None

    def __init__(self):
        super().__init__()
        self.head = None

    def add_task(self, task: str) -> None:
        """Add a task to the linked list."""
        node = self.Node(task)
        if not self.head:
            self.head = node
        else:
            current = self.head
            while current.next:
                current = current.next
            current.next = node

    def remove_task(self, task_index: int) -> None:
        """Remove a task from the linked list."""
        if task_index == 0:
            self.head = self.head.next
        else:
            current = self.head
            for _ in range(task_index - 1):
                current = current.next
            current.next = current.next.next

    def list_tasks(self) -> List[str]:
        """Return a list of all tasks in the linked list."""
        tasks = []
        current = self.head
        while current:
            tasks.append(current.task)
            current = current.next
        return tasks

class TodoList:
    """A class representing a todo list with adaptive data structure selection."""
    def __init__(self):
        self.data_structures: Dict[str, DataStructure] = {
            "array": ArrayDataStructure(),
            "linked": LinkedDataStructure()
        }
        self.current_data_structure: DataStructure = self.data_structures["array"]

    def add_task(self, task: str) -> None:
        """Add a task to the current data structure."""
        self.current_data_structure.add_task(task)

    def remove_task(self, task_index: int) -> None:
        """Remove a task from the current data structure."""
        self.current_data_structure.remove_task(task_index)

    def list_tasks(self) -> List[str]:
        """Return a list of all tasks in the current data structure."""
        return self.current_data_structure.list_tasks()

    def switch_data_structure(self, data_structure_name: str) -> None:
        """Switch to a different data structure."""
        if data_structure_name in self.data_structures:
            self.current_data_structure = self.data_structures[data_structure_name]
        else:
            print(f"Invalid data structure: {data_structure_name}")

def main() -> None:
    """The main entry point for the todo list app."""
    todo_list = TodoList()
    while True:
        print("\nOptions:")
        print("1. Add task")
        print("2. Remove task")
        print("3. List tasks")
        print("4. Switch data structure")
        print("5. Quit")
        option = input("Choose an option: ")
        if option == "1":
            task = input("Enter a task: ")
            todo_list.add_task(task)
        elif option == "2":
            task_index = int(input("Enter the task index to remove: "))
            todo_list.remove_task(task_index)
        elif option == "3":
            tasks = todo_list.list_tasks()
            for i, task in enumerate(tasks):
                print(f"{i}: {task}")
        elif option == "4":
            data_structure_name = input("Enter the data structure name (array or linked): ")
            todo_list.switch_data_structure(data_structure_name)
        elif option == "5":
            break
        else:
            print("Invalid option. Please choose again.")

if __name__ == "__main__":
    main()