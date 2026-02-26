"""
Designs and implements the Instruction Set Architecture (ISA) for the custom GPU-class hardware accelerator.
"""

from enum import Enum
from typing import List, Tuple

class SNNInstructionType(Enum):
    """
    Enum for Spiking Neural Network (SNN) instruction types.
    """
    SPIKE_LOAD = 1
    SPIKE_STORE = 2
    BURST_TRIGGER = 3
    STDP_AWARE_MEMORY_ALLOC = 4

class SNNInstruction:
    """
    Represents an SNN instruction.
    """
    def __init__(self, instruction_type: SNNInstructionType, operands: List[int]):
        """
        Initializes an SNN instruction.

        Args:
        - instruction_type: The type of the instruction.
        - operands: The operands for the instruction.
        """
        self.instruction_type = instruction_type
        self.operands = operands

    def __str__(self):
        """
        Returns a string representation of the instruction.
        """
        return f"{self.instruction_type.name} {self.operands}"

class SNNISA:
    """
    The Instruction Set Architecture (ISA) for the custom GPU-class hardware accelerator.
    """
    def __init__(self):
        """
        Initializes the SNN ISA.
        """
        self.instructions = []

    def add_instruction(self, instruction: SNNInstruction):
        """
        Adds an instruction to the ISA.

        Args:
        - instruction: The instruction to add.
        """
        self.instructions.append(instruction)

    def get_instructions(self) -> List[SNNInstruction]:
        """
        Returns a list of all instructions in the ISA.

        Returns:
        - A list of SNN instructions.
        """
        return self.instructions

    def generate_burst_load_instruction(self, address: int, size: int) -> SNNInstruction:
        """
        Generates a burst load instruction.

        Args:
        - address: The address to load from.
        - size: The size of the burst.

        Returns:
        - The generated burst load instruction.
        """
        return SNNInstruction(SNNInstructionType.SPIKE_LOAD, [address, size])

    def generate_compressed_store_instruction(self, address: int, data: int) -> SNNInstruction:
        """
        Generates a compressed store instruction.

        Args:
        - address: The address to store to.
        - data: The data to store.

        Returns:
        - The generated compressed store instruction.
        """
        return SNNInstruction(SNNInstructionType.SPIKE_STORE, [address, data])

    def generate_burst_trigger_instruction(self, address: int) -> SNNInstruction:
        """
        Generates a burst trigger instruction.

        Args:
        - address: The address to trigger.

        Returns:
        - The generated burst trigger instruction.
        """
        return SNNInstruction(SNNInstructionType.BURST_TRIGGER, [address])

    def generate_stdp_aware_memory_alloc_instruction(self, address: int, size: int) -> SNNInstruction:
        """
        Generates an STDP aware memory allocation instruction.

        Args:
        - address: The address to allocate.
        - size: The size of the allocation.

        Returns:
        - The generated STDP aware memory allocation instruction.
        """
        return SNNInstruction(SNNInstructionType.STDP_AWARE_MEMORY_ALLOC, [address, size])

def main():
    """
    Demonstrates the usage of the SNN ISA.
    """
    sna = SNNISA()

    burst_load_instruction = sna.generate_burst_load_instruction(0x1000, 1024)
    print(burst_load_instruction)

    compressed_store_instruction = sna.generate_compressed_store_instruction(0x2000, 0x1234)
    print(compressed_store_instruction)

    burst_trigger_instruction = sna.generate_burst_trigger_instruction(0x3000)
    print(burst_trigger_instruction)

    stdp_aware_memory_alloc_instruction = sna.generate_stdp_aware_memory_alloc_instruction(0x4000, 2048)
    print(stdp_aware_memory_alloc_instruction)

    sna.add_instruction(burst_load_instruction)
    sna.add_instruction(compressed_store_instruction)
    sna.add_instruction(burst_trigger_instruction)
    sna.add_instruction(stdp_aware_memory_alloc_instruction)

    instructions = sna.get_instructions()
    for instruction in instructions:
        print(instruction)

if __name__ == "__main__":
    main()