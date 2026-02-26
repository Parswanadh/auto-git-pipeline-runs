# Import necessary libraries
import logging
import logging.config
import os
import yaml
import json
from typing import Dict

# Logging Setup
def setup_logging(
    default_path: str = 'logging.yaml',
    default_level: str = 'DEBUG',
    env_key: str = 'LOG_CFG'
) -> None:
    """Setup logging configuration."""
    path = default_path
    value = os.getenv(env_key, None)
    if value:
        path = value
    if os.path.exists(path):
        with open(path, 'rt') as f:
            config = yaml.safe_load(f.read())
            logging.config.dictConfig(config)
    else:
        logging.basicConfig(level=default_level)

# Helper Functions
def load_config(file_path: str) -> Dict:
    """Load configuration from a JSON file."""
    with open(file_path, 'r') as f:
        return json.load(f)

def save_config(file_path: str, config: Dict) -> None:
    """Save configuration to a JSON file."""
    with open(file_path, 'w') as f:
        json.dump(config, f, indent=4)

def get_environment_variable(var_name: str) -> str:
    """Get the value of an environment variable."""
    return os.getenv(var_name)

# Configuration Management
class ConfigManager:
    def __init__(self, file_path: str) -> None:
        self.file_path = file_path
        self.config = load_config(file_path)

    def get_config(self) -> Dict:
        """Get the current configuration."""
        return self.config

    def update_config(self, new_config: Dict) -> None:
        """Update the current configuration."""
        self.config = new_config
        save_config(self.file_path, self.config)

# Common Operations
def validate_input(input_str: str) -> bool:
    """Validate user input."""
    if not input_str:
        return False
    return True

def get_user_input(prompt: str) -> str:
    """Get user input."""
    return input(prompt)

def print_message(message: str) -> None:
    """Print a message to the console."""
    print(message)

# Example usage:
if __name__ == '__main__':
    setup_logging()
    logger = logging.getLogger(__name__)

    config_manager = ConfigManager('config.json')
    config = config_manager.get_config()
    logger.info(f'Loaded configuration: {config}')

    user_input = get_user_input('Enter a task: ')
    if validate_input(user_input):
        logger.info(f'User input: {user_input}')
    else:
        logger.warning('Invalid user input')