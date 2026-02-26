import ahrator_client

# Create a client instance
client = ahrator_client.AhratorClient('http://localhost:8080')

# Send a vision token
vision_token = {'image': 'path/to/image.jpg'}
response = client.send_vision_token(vision_token)
print(response)

# Send a text token
text_token = {'text': 'Hello, world!'}
response = client.send_text_token(text_token)
print(response)

# Send an audio token
audio_token = {'audio': 'path/to/audio.wav'}
response = client.send_audio_token(audio_token)
print(response)