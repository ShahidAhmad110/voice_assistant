import sounddevice as sd
import pandas as pd
import whisper
import numpy as np
from scipy.io.wavfile import write
from sklearn.feature_extraction.text import TfidfVectorizer


def record_audio(filename="audio_data.wav", duration=5, fs=16000):
    print("Recording audio...")
    audio_data = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    write(filename, fs, (audio_data * 32767).astype(np.int16))
    print("Recording finished")
    return audio_data.flatten()



audio = record_audio()
model = whisper.load_model("base")
result = model.transcribe(audio, fp16=False)
print(result["text"])


def speak_to_text(audio_path):
    result = model.transcribe(audio_path)
    text = result["text"]
    print("You said: ", text)
    return text.lower()


dataset = pd.read_csv("alexa_data.csv")
print(dataset.head())


vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(dataset["prompt"])
print(X.shape)








