<div align="center">

<img src="assets/icon.svg" width="88" height="88" alt="">

# hear

**Let Claude read your audio.** A Claude Code skill that turns a recording into a timed transcript, a timeline of sounds and a spectrogram.

Local · free · no API key · no GPU · works with every Claude model

<img src="docs/spectrogram.png" alt="Spectrogram made by hear: speech, silence, a rising tone and clicks" width="100%">

</div>

Claude reads text and sees images, but it does not take audio. `hear` does the listening on your own computer and hands Claude something it can read. Your recording is not uploaded anywhere.

## Install

You need Python 3.10 or newer.

```bash
git clone https://github.com/briembra/claude-hear
cd claude-hear
python install.py
```

Restart Claude Code and ask:

> What do you hear in `meeting.mp3`?<br>
> When does the dog bark in `video.mp4`?<br>
> Make Dutch subtitles for `interview.m4a`.

The first run downloads the models (a few hundred MB). After that it works offline.

## What you get

```
# mix.wav: 0:29.1 of audio

## Level
peak -3.1 dBFS, average -24.4 dBFS, clipped samples 0
silences: 0:00.9-0:01.7, 0:04.8-0:05.7, 0:08.5-0:11.3

## Sounds (model estimate; times are accurate to about 1 s)
0:00.0-0:10.0  Speech synthesizer (85%), Speech (75%)
0:12.0-0:17.0  Cat (85%), Domestic animals (80%)
0:18.0-0:21.0  Quack (73%), Duck (51%)
0:22.0-0:25.0  Stream (29%)
```

followed by the transcript with time stamps. (Shortened example.)

## Use it without Claude

```bash
python hear/hear.py recording.mp3 --picture spec.png
python hear/hear.py video.mp4 --srt video.srt
python hear/hear.py long.wav --no-speech --find laughter,applause
```

| Option | What it does |
|---|---|
| `--language nl` | Skip language detection |
| `--model auto` | `tiny`, `base`, `small`, `medium`, `large-v3-turbo`. `auto` looks at your machine, see below |
| `--specs` | Show what your machine can handle |
| `--start`, `--end` | Only this part, in seconds |
| `--find dog,siren` | Search [527 sound classes](https://research.google.com/audioset/ontology/index.html) by name |
| `--words` | Time stamp for every word |
| `--srt`, `--json`, `--picture` | Save subtitles, the full report, the spectrogram |
| `--no-speech`, `--no-sounds` | Do only half the work |
| `--force-speech` | Transcribe even when no voice was detected |
| `--threshold 0.25` | How sure the sound model must be |

## Adapts to your computer

| Situation | Whisper model |
|---|---|
| Less than 700 MB memory free | `tiny` |
| Less than 1.5 GB memory free | `base` |
| Fewer than 4 processor threads | `base` |
| Fewer than 8 threads and more than 10 minutes of audio | `base` |
| Otherwise | `small` |

The report says which model was used and why.

## How it stays small

- **Read in blocks.** Audio is decoded a piece at a time, so a long recording does not need more memory than a short one for sound recognition.
- **A tiny sound model.** [CED-tiny](https://huggingface.co/mispeech/ced-tiny) is a 7 MB file, run with ONNX Runtime. No PyTorch.
- **Whisper in 8-bit**, and only when a voice was actually heard.
- **Bounded retries**, so repeating audio such as songs does not make Whisper try again and again.

## Measured

On an 8-core desktop CPU (Ryzen 7 5700X3D), with computer-generated English speech. A typical office laptop will be slower.

| Task | Time | Peak memory |
|---|---|---|
| 10 min, sounds only | 7 s | 121 MB |
| 10 min, sounds and spectrogram | 7 s | 158 MB |
| 10 min, everything, `small` | 160 s | 1.1 GB |
| 10 min, everything, `base` | 55 s | 505 MB |
| 67 s, everything, `small` | 11 s | 789 MB |
| 67 s, everything, `base` with `--words` | 5 s | 394 MB |

The 10 minute file repeats one short passage, which is hard on Whisper; varied speech is faster.

Memory of the speech model alone, 8-bit compared with 32-bit (`small`, 71 s): 1023 MB against 1744 MB.

## What it cannot do

This is not the same as a model that hears audio itself.

- No tone of voice, emotion or sarcasm.
- It does not say who is speaking.
- It cannot judge whether a mix or a song sounds good.
- Sound labels are guesses. Short or quiet sounds under music are easily missed, and times are accurate to about 1 s.
- Accuracy on real-world recordings and on languages other than English has not been measured here.

## Development

```bash
python -m unittest discover tests
```

## Built on

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT) running [OpenAI Whisper](https://github.com/openai/whisper) (MIT)
- [CED](https://github.com/RicherMans/CED) audio tagging, weights under Apache-2.0
- [PyAV](https://github.com/PyAV-Org/PyAV), [ONNX Runtime](https://onnxruntime.ai), [NumPy](https://numpy.org), [Matplotlib](https://matplotlib.org)

Models are downloaded from Hugging Face on first use and are not part of this repository. Code: [MIT](LICENSE).
