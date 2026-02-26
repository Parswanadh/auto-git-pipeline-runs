import numpy as np
from isa_design import STDPParameters
from memory_compression import SpikeCompressor

class StochasticNeuronCircuit:
    def __init__(
        self,
        num_inputs: int,
        weights: np.ndarray,
        bias: float,
        threshold: float,
        learning_rate: float,
        stdp_params: STDPParameters,
        compressor: SpikeCompressor
    ):
        """
        Initialize a stochastic neuron circuit with configurable parameters
        
        :param num_inputs: Number of input synapses
        :param weights: Initial synaptic weights (shape: (num_inputs,))
        :param bias: Neuron bias term
        :param threshold: Activation threshold for spike generation
        :param learning_rate: Learning rate for STDP updates
        :param stdp_params: STDP learning parameters
        :param compressor: Spike compression module
        """
        self.num_inputs = num_inputs
        self.weights = weights
        self.bias = bias
        self.threshold = threshold
        self.learning_rate = learning_rate
        self.stdp_params = stdp_params
        self.compressor = compressor
        self.last_spike_time = 0.0
        self.spike_history = []
    
    def generate_spike(self, input_spikes: np.ndarray, current_time: float) -> bool:
        """
        Generate spike output based on stochastic membrane potential
        
        :param input_spikes: Input spike events (shape: (num_inputs,))
        :param current_time: Current simulation time
        :return: True if spike generated, False otherwise
        """
        membrane_potential = np.dot(input_spikes, self.weights) + self.bias
        stochastic_factor = np.random.rand()
        spike_threshold = self.threshold + stochastic_factor * 0.1
        
        if membrane_potential >= spike_threshold:
            self.last_spike_time = current_time
            self.spike_history.append(current_time)
            return True
        return False
    
    def update_weights(self, pre_spikes: np.ndarray, post_spikes: np.ndarray, current_time: float):
        """
        Update synaptic weights using STDP learning rule
        
        :param pre_spikes: Pre-synaptic spike times (shape: (num_inputs,))
        :param post_spikes: Post-synaptic spike times (shape: (num_inputs,))
        :param current_time: Current simulation time
        """
        for i in range(self.num_inputs):
            if pre_spikes[i] and post_spikes[i]:
                dt = current_time - post_spikes[i]
                if dt > 0:
                    weight_change = self.learning_rate * (
                        np.exp(-dt / self.stdp_params.post_delay) - 
                        np.exp(-dt / self.stdp_params.pre_delay)
                    )
                    self.weights[i] += weight_change
    
    def process_spikes(self, spike_batch: np.ndarray, current_time: float) -> list:
        """
        Process spike batch through neuron circuit
        
        :param spike_batch: Spike batch (shape: (batch_size, num_inputs))
        :param current_time: Current simulation time
        :return: List of generated spike times
        """
        generated_spikes = []
        for batch_index in range(spike_batch.shape[0]):
            input_spikes = spike_batch[batch_index]
            spike_generated = self.generate_spike(input_spikes, current_time)
            if spike_generated:
                generated_spikes.append(current_time)
        return generated_spikes
    
    def compress_spike_output(self, spike_times: list) -> str:
        """
        Compress spike output using context-adaptive encoding
        
        :param spike_times: List of spike times
        :return: Compressed spike representation
        """
        return self.compressor.compress(spike_times)
    
    def decompress_spike_input(self, compressed_data: str) -> np.ndarray:
        """
        Decompress spike input from compressed format
        
        :param compressed_data: Compressed spike data
        :return: Decompressed spike array
        """
        return self.compressor.decompress(compressed_data)

if __name__ == "__main__":
    import unittest
    from unittest.mock import MagicMock
    
    class TestStochasticNeuronCircuit(unittest.TestCase):
        def setUp(self):
            self.neuron = StochasticNeuronCircuit(
                num_inputs=3,
                weights=np.array([0.5, 0.3, 0.7]),
                bias=0.2,
                threshold=1.0,
                learning_rate=0.01,
                stdp_params=STDPParameters(post_delay=10.0, pre_delay=5.0),
                compressor=SpikeCompressor()
            )
        
        def test_stochastic_spike_generation(self):
            input_spikes = np.array([1.0, 0.0, 1.0])
            spike = self.neuron.generate_spike(input_spikes, 100.0)
            self.assertTrue(spike)
        
        def test_weight_update(self):
            pre_spikes = np.array([100.0, 0.0, 100.0])
            post_spikes = np.array([105.0, 0.0, 110.0])
            current_time = 120.0
            self.neuron.update_weights(pre_spikes, post_spikes, current_time)
            self.assertGreater(self.neuron.weights[0], 0.5)
            self.assertLess(self.neuron.weights[2], 0.7)
    
    unittest.main()