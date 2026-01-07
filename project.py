import threading
import sys

try:
    import pyaudio
    import numpy as np
    import matplotlib.pyplot as plt
    import wave
    import speech_recognition as sr
    from speech_recognition import AudioData
except ImportError as e:
    print(f"Missing library: {e.name}")
    print("\nInstall commands:")
    print("Windows: pip install SpeechRecognition pyaudio numpy matplotlib")
    print("macOS: brew install portaudio && pip install SpeechRecognition pyaudio numpy matplotlib")
    sys.exit(1)

stop_event = threading.Event()


def wait_for_enter():
    input()
    stop_event.set()


def record_audio(label):
    """Record audio from the default microphone until Enter is pressed.

    Returns:
        tuple(bytes, int, int): (raw_bytes, sample_rate, sample_width)
    """
    stop_event.clear()

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=1024)

    frames = []
    print(f"\n--- {label}")
    print("Press Enter to stop...")

    threading.Thread(target=wait_for_enter, daemon=True).start()

    print("Recording", end="", flush=True)
    while not stop_event.is_set():
        frames.append(stream.read(1024, exception_on_overflow=False))
        print(".", end="", flush=True)

    print(" Done")
    stream.stop_stream()
    stream.close()

    width = p.get_sample_size(pyaudio.paInt16)
    p.terminate()

    return b"".join(frames), 16000, width


def analyze_audio(data, rate):
    samples = np.frombuffer(data, dtype=np.int16)
    return {
        'duration': len(samples) / rate,
        'avg_volume': float(np.mean(np.abs(samples))) if samples.size else 0.0,
        'max_volume': float(np.max(np.abs(samples))) if samples.size else 0.0,
        'samples': samples
    }


def transcribe(data, rate, width):
    recognizer = sr.Recognizer()
    try:
        return recognizer.recognize_google(AudioData(data, rate, width))
    except Exception:
        return "[could not transcribe]"


def display_stats(stats, text, label):
    print(f"\n{'-' * 40}")
    print(f"{label}")
    print(f"{'-' * 40}")
    print(f"Duration: {stats['duration']:.2f} seconds")
    print(f"Average Amplitude: {stats['avg_volume']:.0f}")
    print(f"Maximum Amplitude: {stats['max_volume']:.0f}")
    print(f"Transcription: {text}")


def compare(stats1, stats2):
    print("\n" + "=" * 40)
    print("COMPARISON RESULTS")
    print("=" * 40)

    if stats1['duration'] > stats2['duration']:
        longer = "Recording 1"
        diff = ((stats1['duration'] - stats2['duration']) / stats2['duration'] * 100) if stats2['duration'] != 0 else 0
    else:
        longer = "Recording 2"
        diff = ((stats2['duration'] - stats1['duration']) / stats1['duration'] * 100) if stats1['duration'] != 0 else 0

    print(f"{longer} is longer by {diff:.1f}%")

    if stats1['avg_volume'] > stats2['avg_volume']:
        louder = "Recording 1"
        diff = ((stats1['avg_volume'] - stats2['avg_volume']) / stats2['avg_volume'] * 100) if stats2['avg_volume'] != 0 else 0
    else:
        louder = "Recording 2"
        diff = ((stats2['avg_volume'] - stats1['avg_volume']) / stats1['avg_volume'] * 100) if stats1['avg_volume'] != 0 else 0

    print(f"{louder} is louder by {diff:.1f}%")


def plot_both(stats1, stats2, rate):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))

    t1 = np.linspace(0, len(stats1['samples']) / rate, len(stats1['samples']))
    ax1.plot(t1, stats1['samples'], color='blue', linewidth=0.5)
    ax1.set_title(f"Recording 1 (normal) - Duration: {stats1['duration']:.2f}s, Avg:{stats1['avg_volume']:.0f}")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-35000, 35000)

    t2 = np.linspace(0, len(stats2['samples']) / rate, len(stats2['samples']))
    ax2.plot(t2, stats2['samples'], color='red', linewidth=0.5)
    ax2.set_title(f"Recording 2 (Modified) - Duration: {stats2['duration']:.2f}s, Avg:{stats2['avg_volume']:.0f}")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Amplitude")
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-35000, 35000)

    plt.tight_layout()
    plt.show()


def save_wav(filename, data, rate, width):
    """Save raw PCM bytes to a WAV file."""
    try:
        with wave.open(filename, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(width)
            wf.setframerate(rate)
            wf.writeframes(data)
        print(f"Saved WAV: {filename}")
    except Exception as e:
        print(f"Error saving WAV: {e}")


def plot_wav_file(filename):
    """Load a WAV file and plot its waveform using matplotlib."""
    try:
        with wave.open(filename, 'rb') as wf:
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
            sampwidth = wf.getsampwidth()
            dtype = np.int16 if sampwidth == 2 else np.uint8
            samples = np.frombuffer(frames, dtype=dtype)
            t = np.linspace(0, len(samples) / rate, len(samples))

            plt.figure(figsize=(10, 4))
            plt.plot(t, samples, linewidth=0.5)
            plt.title(f"Waveform: {filename}")
            plt.xlabel("Time (s)")
            plt.ylabel("Amplitude")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
    except Exception as e:
        print(f"Error plotting WAV file: {e}")


def main():
    print("=" * 40)
    print("Audio Recording and Analysis")
    print("=" * 40)
    print("Record twice and compare your voice!")

    audio1, rate1, width1 = record_audio("Recording 1: Please speak normally into the microphone.")
    stats1 = analyze_audio(audio1, rate1)
    text1 = transcribe(audio1, rate1, width1)
    display_stats(stats1, text1, "Recording 1 Stats")

    # Save the first recording to speech.wav and show it
    save_wav('speech.wav', audio1, rate1, width1)
    plot_wav_file('speech.wav')

    input("\nPress Enter, then speak Louder or Faster...")

    audio2, rate2, width2 = record_audio("Recording 2: Change your voice")
    stats2 = analyze_audio(audio2, rate2)
    text2 = transcribe(audio2, rate2, width2)
    display_stats(stats2, text2, "Recording 2 Stats")

    compare(stats1, stats2)
    plot_both(stats1, stats2, rate1)

if __name__ == "__main__":
    main()