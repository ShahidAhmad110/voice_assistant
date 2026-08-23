import datetime
import random
import webbrowser
import sounddevice as sd
import pandas as pd
import whisper
import pyttsx3
import numpy as np
from scipy.io.wavfile import write
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier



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


def speak_to_text(audio):
    result = model.transcribe(audio, fp16=False)
    text = result["text"]
    print("You said: ", text)
    return text.lower()


dataset = pd.read_csv("alexa_data.csv")
print(dataset.head())


vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(dataset["prompt"])
print(X.shape)


intent_model = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000)
intent_model.fit(X, dataset["intent"])

print(intent_model.score(X, dataset["intent"]))


def predict_intent(text):
    x_test = vectorizer.transform([text])
    intent = intent_model.predict(x_test)
    print("Dected intent: ", text)
    return intent[0]

def perform_action(intent, prompt=""):

    if intent == "play_music":
        webbrowser.open("https://www.youtube.com/results?search_query=music")
        return "Playing music on YouTube"

    elif intent == "open_website":
        if "youtube" in prompt:
            webbrowser.open("https://www.youtube.com")
            return "Opening YouTube"
        elif "google" in prompt:
            webbrowser.open("https://www.google.com")
            return "Opening Google"
        return "Which website should I open?"

    elif intent == "news":
        webbrowser.open("https://news.google.com")
        return "Here are today's headlines"

    elif intent == "date_time":
        now = datetime.datetime.now()
        return now.strftime("It is %I:%M %p on %B %d, %Y")

    elif intent == "jokes_fun":
        jokes = [
            "Why do programmers hate nature? Too many bugs!",
            "Why did the computer go to the doctor? It caught a virus!",
            "I would tell you a UDP joke, but you might not get it."
        ]
        return random.choice(jokes)

    elif intent == "general_qa":
        webbrowser.open(f"https://www.google.com/search?q={prompt.replace(' ', '+')}")
        return "Here is what I found on Google"

    else:
        return "Sorry, I didn't understand that."


engine = pyttsx3.init("sapi5")

voices = engine.getProperty("voices")
engine.setProperty("voice", voices[1].id)
engine.setProperty("rate", 160)
engine.setProperty("volume",1.0)

def speak(text):
    print("Alexa: ", text)
    engine.say(text)
    engine.runAndWait()

def run_assistant():
    audio = record_audio("audio_data.wav")
    text = speak_to_text(audio)
    intent = predict_intent(text)
    response = perform_action(intent, text)
    speak(response)

run_assistant()

print("Program excuted successfully")