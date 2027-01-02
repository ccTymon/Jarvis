import threading                         # https://docs.python.org/3/library/threading.html
import ollama                            # https://github.com/ollama/ollama-python
import numpy as np                       # https://numpy.org/doc/

import sounddevice as sd                 # Microphone input: https://python-sounddevice.readthedocs.io/
from openwakeword.model import Model     # https://github.com/dscripka/openWakeWord
from openwakeword.vad import VAD         # detects whether someone is talking (same link as above)

from faster_whisper import WhisperModel  # speech to text: https://github.com/SYSTRAN/faster-whisper
from piper_tts import PiperVoice         # output speech: https://github.com/OHF-Voice/piper1-gpl

from Agent import ask, AGENT, SYSTEM

mic = sd.InputStream(samplerate=16000, channels=1, dtype="int16")
mic.start()
model = Model(wakeword_models=["jarvis_v1.onnx"], inference_framework="onnx")
vad = VAD()
stt = WhisperModel("small.en", device="cpu", compute_type="int8")     # stt "speech to text", small.en bigger than base.en english model
voice = PiperVoice.load("en_US-joe-medium.onnx")



def speak(text: str):
    for out_chunk in voice.synthesize(text):
        sd.play(out_chunk.audio_int16_array, out_chunk.sample_rate)   # start playing
        sd.wait()

def listen():
    """Listen us command"""   
    chunks = []                      # pieces of command
    quiet = 0          
    started = False                   # talking has started

    while quiet < 15:                           # if 15 silent in a row
        audio, _ = mic.read(1280)               # get 80 ms of sound
        chunks.append(audio)                    # keep it
        if vad.predict(audio[:, 0]) > 0.5:
            started = True                      # talking has started
            print("Hearing things...")
            quiet = 0                # you're talking: restart the count
        else:
            if not started and len(chunks) < 250:                  # if not started, don't count silenc until 20 sec
                pass
            else:
                quiet += 1               # silence: count one more

    if not started:
        print("I didn't hear anything.")
        return "kill yourself"   # if nothing was said, return a command to kill the program
    
    recording = np.concatenate(chunks)   # join the pieces
    speech = recording[:, 0].astype(np.float32) / 32768.0   # convert to float32   
    command = "".join(s.text for s in stt.transcribe(speech)[0])
    print(f"You said: {command}")    
    return command

print("Booting")
messages = [{"role": "system", "content": SYSTEM}]     # who Jarvis is

while True:
    # Get the next 80 ms of sound (1280 / 16000 = 0.08 seconds).
    audio, _ = mic.read(1280)

    scores = model.predict(audio[:, 0])
    if scores["jarvis_v1"] > 0.5:
        print("Yes?")

        threading.Thread(
            target=ollama.chat,
            kwargs={"model": AGENT, "messages": []},
            daemon=True,
        ).start()

        speak("whats up?") 
        while True:
            command = listen()  # listen up 

            if "kill yourself" in command.lower() or "shut down" in command.lower():
                ollama.chat(model=AGENT, messages=[], keep_alive=0) 
                break

            answer = ask(messages, command)  # ask Jarvis to answer the command
            
            print("Jarvis:", answer)
            speak(answer)  # say the answer

        model.reset()  # reset the model state after a wakeword is detected



