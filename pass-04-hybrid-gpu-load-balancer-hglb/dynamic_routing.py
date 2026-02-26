import numpy as np
import torch
from typing import Dict, List

class DynamicRoutingModule:
    """
    Dynamically routes tasks to GPUs based on current workload and availability.

    Attributes:
        gpu_workloads (Dict[int, float]): Current workload of each GPU.
        gpu_availability (Dict[int, bool]): Availability of each GPU.
        routing_table (Dict[str, int]): Routing table mapping task types to GPUs.
    """

    def __init__(self, num_gpus: int):
        """
        Initializes the dynamic routing module.

        Args:
            num_gpus (int): Number of GPUs available.
        """
        self.gpu_workloads = {i: 0.0 for i in range(num_gpus)}
        self.gpu_availability = {i: True for i in range(num_gpus)}
        self.routing_table = {}

    def update_gpu_workloads(self, gpu_id: int, workload: float):
        """
        Updates the workload of a GPU.

        Args:
            gpu_id (int): ID of the GPU.
            workload (float): New workload of the GPU.
        """
        self.gpu_workloads[gpu_id] = workload

    def update_gpu_availability(self, gpu_id: int, available: bool):
        """
        Updates the availability of a GPU.

        Args:
            gpu_id (int): ID of the GPU.
            available (bool): Availability of the GPU.
        """
        self.gpu_availability[gpu_id] = available

    def route_task(self, task_type: str) -> int:
        """
        Routes a task to a GPU based on the current workload and availability.

        Args:
            task_type (str): Type of the task.

        Returns:
            int: ID of the GPU to route the task to.
        """
        available_gpus = [gpu_id for gpu_id, available in self.gpu_availability.items() if available]
        if not available_gpus:
            raise ValueError("No available GPUs")

        # Find the GPU with the lowest workload
        gpu_id = min(available_gpus, key=lambda x: self.gpu_workloads[x])
        return gpu_id

    def update_routing_table(self, task_type: str, gpu_id: int):
        """
        Updates the routing table.

        Args:
            task_type (str): Type of the task.
            gpu_id (int): ID of the GPU.
        """
        self.routing_table[task_type] = gpu_id


class HGLB:
    """
    Hybrid GPU Load Balancer.

    Attributes:
        dynamic_routing_module (DynamicRoutingModule): Dynamic routing module.
        expert_specialization_module (Dict[str, int]): Expert specialization module.
    """

    def __init__(self, num_gpus: int):
        """
        Initializes the HGLB.

        Args:
            num_gpus (int): Number of GPUs available.
        """
        self.dynamic_routing_module = DynamicRoutingModule(num_gpus)
        self.expert_specialization_module = {}

    def assign_task(self, task_type: str) -> int:
        """
        Assigns a task to a GPU.

        Args:
            task_type (str): Type of the task.

        Returns:
            int: ID of the GPU to assign the task to.
        """
        # Check if the task type is in the expert specialization module
        if task_type in self.expert_specialization_module:
            gpu_id = self.expert_specialization_module[task_type]
        else:
            # Route the task using the dynamic routing module
            gpu_id = self.dynamic_routing_module.route_task(task_type)

        return gpu_id


def main():
    # Create an HGLB instance
    hglb = HGLB(4)

    # Assign tasks to GPUs
    task_types = ["vision", "text", "audio"]
    for task_type in task_types:
        gpu_id = hglb.assign_task(task_type)
        print(f"Task {task_type} assigned to GPU {gpu_id}")

    # Update GPU workloads and availability
    hglb.dynamic_routing_module.update_gpu_workloads(0, 0.5)
    hglb.dynamic_routing_module.update_gpu_availability(1, False)

    # Assign tasks to GPUs again
    for task_type in task_types:
        gpu_id = hglb.assign_task(task_type)
        print(f"Task {task_type} assigned to GPU {gpu_id}")


if __name__ == "__main__":
    main()