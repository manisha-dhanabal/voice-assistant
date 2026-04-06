from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import whisper
import requests
import threading
import os
import uuid

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)
model = whisper.load_model("base")

def speak(text):
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty('rate', 120)
        engine.setProperty('volume', 1.0)
        voices = engine.getProperty('voices')
        if len(voices) > 1:
            engine.setProperty('voice', voices[1].id)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        print(f"TTS error: {e}")

def clean_response(text):
    import re
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)   # **bold**
    text = re.sub(r'\*(.+?)\*', r'\1', text)         # *italic*
    text = re.sub(r'`(.+?)`', r'\1', text)           # `code`
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)  # headings
    text = re.sub(r'^[\*\-\+]\s+', '', text, flags=re.MULTILINE)  # bullets
    text = re.sub(r'[*_~`>#]', '', text)             # leftover chars
    text = re.sub(r'\n{2,}', ' ', text)              # blank lines
    text = re.sub(r'\s{2,}', ' ', text)              # extra spaces
    return text.strip()

def ask_llm(user_input):
    system_prompt = (
        "You are an offline healthcare voice assistant for rural communities in India. "
        "You are an expert in fever, malaria, dengue, typhoid, tuberculosis, diabetes, "
        "hypertension, asthma, anemia, cholera, COVID-19, heart disease, and mental health. "
        "Keep responses short, simple, and helpful. No markdown formatting."
    )
    payload = {
        "model": "gemma:2b",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ],
        "stream": False
    }
    try:
        res = requests.post("http://localhost:11434/api/chat", json=payload, timeout=30)
        return res.json()["message"]["content"]
    except Exception as e:
        return f"Sorry, make sure Ollama is running. Error: {str(e)}"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    data = request.json
    user_text = data.get('text', '').strip()
    if not user_text:
        return jsonify({'response': 'No input received.'})
    response = ask_llm(user_text)
    response = clean_response(response)
    # TTS is handled by the browser — no server-side speak() here
    return jsonify({'response': response})

@app.route('/transcribe', methods=['POST'])
def transcribe():
    save_path = None
    try:
        audio_file = request.files.get('audio')
        if not audio_file:
            return jsonify({'error': 'No audio file received'}), 400
        # Use a unique filename to avoid concurrent-request collisions
        save_path = f'audio_{uuid.uuid4().hex}.webm'
        audio_file.save(save_path)
        result = model.transcribe(save_path)
        text = result['text'].strip()
        return jsonify({'text': text})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if save_path and os.path.exists(save_path):
            os.remove(save_path)

@app.route('/ping')
def ping():
    return jsonify({'status': 'online'})

if __name__ == '__main__':
    import socket
    hostname = socket.gethostname()
    try:
        local_ip = socket.gethostbyname(hostname)
    except Exception:
        local_ip = '127.0.0.1'
    print("=" * 50)
    print("  JARVIS Healthcare Assistant - Starting Up")
    print("=" * 50)
    print(f"  Open on laptop:  http://localhost:5000")
    print(f"  Open on mobile:  http://{local_ip}:5000")
    print("  (Make sure laptop and phone are on same WiFi)")
    print("  Browser TTS is active — no speakers needed on server")
    print("=" * 50)
    app.run(host='0.0.0.0', port=5000, debug=False)
