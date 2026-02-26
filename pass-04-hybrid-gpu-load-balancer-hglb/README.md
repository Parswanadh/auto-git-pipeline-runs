 import torch
from engine import Engine

# Create an engine instance
engine = Engine(config_file='config.json')

# Prepare input data (e.g., vision tokens)
input_data = torch.randn(1, 3, 224, 224)

# Submit the inference request
response = engine.submit_request(input_data)

# Print the response
print(response)