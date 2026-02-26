"""
Expert Specialization Module for Hybrid GPU Load Balancer (HGLB)

This module assigns tasks to GPUs based on their strengths, ensuring optimal resource utilization.
"""

import numpy as np
from typing import Dict, List

class ExpertSpecializationModule:
    """
    Expert Specialization Module for HGLB.

    Attributes:
    - gpu_capabilities (Dict): Dictionary of GPU capabilities, where each key is a GPU ID and each value is a dictionary of task types with their corresponding execution speeds.
    - task_types (List): List of supported task types (e.g., vision, text, audio).

    Methods:
    - assign_tasks: Assigns tasks to GPUs based on their strengths.
    - update_gpu_capabilities: Updates the GPU capabilities dictionary.
    """

    def __init__(self, gpu_capabilities: Dict, task_types: List):
        """
        Initializes the Expert Specialization Module.

        Args:
        - gpu_capabilities (Dict): Dictionary of GPU capabilities.
        - task_types (List): List of supported task types.
        """
        self.gpu_capabilities = gpu_capabilities
        self.task_types = task_types

    def assign_tasks(self, tasks: List) -> Dict:
        """
        Assigns tasks to GPUs based on their strengths.

        Args:
        - tasks (List): List of tasks to be assigned.

        Returns:
        - task_assignments (Dict): Dictionary of task assignments, where each key is a task ID and each value is the assigned GPU ID.
        """
        task_assignments = {}
        for task in tasks:
            # Find the GPU with the highest execution speed for the task type
            gpu_id = max(self.gpu_capabilities, key=lambda gpu: self.gpu_capabilities[gpu].get(task['type'], 0))
            task_assignments[task['id']] = gpu_id
        return task_assignments

    def update_gpu_capabilities(self, gpu_id: str, capabilities: Dict):
        """
        Updates the GPU capabilities dictionary.

        Args:
        - gpu_id (str): ID of the GPU to be updated.
        - capabilities (Dict): Dictionary of updated GPU capabilities.
        """
        self.gpu_capabilities[gpu_id] = capabilities


def main():
    # Example usage:
    gpu_capabilities = {
        'gpu1': {'vision': 100, 'text': 50, 'audio': 20},
        'gpu2': {'vision': 80, 'text': 120, 'audio': 30},
        'gpu3': {'vision': 60, 'text': 90, 'audio': 40}
    }
    task_types = ['vision', 'text', 'audio']
    tasks = [
        {'id': 1, 'type': 'vision'},
        {'id': 2, 'type': 'text'},
        {'id': 3, 'type': 'audio'}
    ]

    expert_specialization_module = ExpertSpecializationModule(gpu_capabilities, task_types)
    task_assignments = expert_specialization_module.assign_tasks(tasks)
    print(task_assignments)


if __name__ == '__main__':
    main()