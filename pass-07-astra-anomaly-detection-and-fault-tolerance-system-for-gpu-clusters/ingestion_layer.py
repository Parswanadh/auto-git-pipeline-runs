"""
ingestion_layer.py: Real-time Data Ingestion Layer (RDIL) for Astra.

This module is responsible for ingesting data from various sources, 
processing it in real-time, and forwarding it to the Distributed 
Processing Layer (DPL) for further analysis.
"""

import os
import json
from typing import Dict
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable
from logging.config import dictConfig

# Configure logging
dictConfig({
    'version': 1,
    'formatters': {
        'default': {
            'format': '[%(asctime)s] %(levelname)s in %(module)s: %(message)s',
        }
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'stream': 'ext://sys.stdout',
            'formatter': 'default'
        }
    },
    'root': {
        'level': 'INFO',
        'handlers': ['console']
    }
})

def configure_kafka_producer(bootstrap_servers: str, topic: str) -> KafkaProducer:
    """
    Configure a Kafka producer to send data to the specified topic.

    Args:
    - bootstrap_servers (str): A comma-separated list of Kafka brokers.
    - topic (str): The Kafka topic to produce to.

    Returns:
    - KafkaProducer: A configured Kafka producer.
    """
    try:
        producer = KafkaProducer(bootstrap_servers=bootstrap_servers)
        return producer
    except NoBrokersAvailable:
        raise RuntimeError("No Kafka brokers available")

class IngestionLayer:
    """
    Real-time Data Ingestion Layer (RDIL) for Astra.

    This class is responsible for ingesting data from various sources, 
    processing it in real-time, and forwarding it to the Distributed 
    Processing Layer (DPL) for further analysis.
    """

    def __init__(self, bootstrap_servers: str, topic: str):
        """
        Initialize the IngestionLayer instance.

        Args:
        - bootstrap_servers (str): A comma-separated list of Kafka brokers.
        - topic (str): The Kafka topic to produce to.
        """
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.producer = configure_kafka_producer(bootstrap_servers, topic)

    def ingest_data(self, data: Dict[str, str]) -> None:
        """
        Ingest data from various sources and forward it to the DPL.

        Args:
        - data (Dict[str, str]): The data to ingest and forward.
        """
        try:
            # Process the data in real-time (e.g., transform, filter)
            processed_data = self.process_data(data)
            # Send the processed data to the DPL via Kafka
            self.producer.send(self.topic, value=json.dumps(processed_data).encode('utf-8'))
        except Exception as e:
            # Handle any exceptions that occur during ingestion
            print(f"Error ingesting data: {e}")

    def process_data(self, data: Dict[str, str]) -> Dict[str, str]:
        """
        Process the ingested data in real-time (e.g., transform, filter).

        Args:
        - data (Dict[str, str]): The data to process.

        Returns:
        - Dict[str, str]: The processed data.
        """
        # Implement data processing logic here (e.g., transform, filter)
        # For demonstration purposes, we'll simply return the original data
        return data

if __name__ == "__main__":
    # Example usage
    bootstrap_servers = "localhost:9092"
    topic = "astra_data"
    ingestion_layer = IngestionLayer(bootstrap_servers, topic)

    # Ingest some sample data
    sample_data = {"token": "vision", "value": "image_data"}
    ingestion_layer.ingest_data(sample_data)