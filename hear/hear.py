"""hear: turn audio or video into a text report and a picture that Claude can read.

Runs locally on the CPU. The recording is read in blocks, so memory use does not
grow with its length. Models: faster-whisper (speech) and CED-tiny (sounds).
"""
import argparse
import ctypes
import gc
import json
import os
import sys
from ctypes import wintypes
from pathlib import Path

import numpy as np

__version__ = "1.0.0"
MODELS = Path(os.environ.get("HEAR_MODELS") or Path(__file__).resolve().parent / "models")
CED_URL = "https://huggingface.co/mispeech/ced-tiny/resolve/main/"
RATE = 16000
BLOCK = 60 * RATE  # samples read at a time
STEP = RATE // 10  # 100 ms, the unit for levels and silences
WINDOW, HOP = 2 * RATE, RATE  # sound recognition
SPEECH_CHUNK = 120 * RATE
THREADS = max(1, min(8, (os.cpu_count() or 2) // 2))
VOICE_WORDS = ("speech", "speak", "conversation", "narration", "whisper", "sing",
               "rapping", "shout", "yell", "choir", "babbl", "chatter")
VAGUE = {"Animal", "Domestic animals, pets"}


# ---------------------------------------------------------------- machine

def _windows_dll(name):
    return ctypes.WinDLL(name, use_last_error=True)


def peak_ram_mb():
    """Peak memory of this process in MB."""
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak", "current", "paged_peak", "paged", "nonpaged_peak",
                    "nonpaged", "pagefile", "pagefile_peak")]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = _windows_dll("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        get_info = _windows_dll("psapi").GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        get_info(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return counters.peak / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


def free_ram_mb():
    """Memory still available, or None when the system does not say."""
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_uint64) for name in (
                    "total", "available", "page_total", "page_free",
                    "virtual_total", "virtual_free", "extended")]

        status = Status()
        status.length = ctypes.sizeof(status)
        if _windows_dll("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available / 2**20
        return None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


# ---------------------------------------------------------------- audio

def blocks(path, start=0.0, end=None, size=BLOCK):
    """Yield mono 16 kHz float32 blocks from any audio or video file."""
    import av

    skip = int(start * RATE)
    left = None if end is None else max(int(end * RATE) - skip, 0)
    pending, held = [], 0

    def frames():
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise ValueError("this file has no audio track")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
            for frame in container.decode(audio=0):
                yield from resampler.resample(frame)
            yield from resampler.resample(None)

    for frame in frames():
        samples = frame.to_ndarray().reshape(-1)
        if skip:
            drop = min(skip, len(samples))
            samples, skip = samples[drop:], skip - drop
        if left is not None:
            samples = samples[:left]
            left -= len(samples)
        if len(samples):
            pending.append(samples)
            held += len(samples)
        while held >= size:
            joined = np.concatenate(pending)
            yield joined[:size].astype(np.float32) / 32768
            pending, held = [joined[size:]], held - size
        if left == 0:
            break
    if held:
        yield np.concatenate(pending).astype(np.float32) / 32768


class Levels:
    """Loudness, clipping and silences, collected block by block."""

    def __init__(self):
        self.peak, self.squares, self.count, self.clipped = 0.0, 0.0, 0, 0
        self.rms = []

    def add(self, block):
        self.peak = max(self.peak, float(np.abs(block).max()))
        self.squares += float(np.dot(block, block))
        self.count += len(block)
        self.clipped += int(np.sum(np.abs(block) >= 0.999))
        frames = block[: len(block) // STEP * STEP].reshape(-1, STEP)
        self.rms.append(np.sqrt(np.mean(frames**2, axis=1)))

    def result(self, offset):
        def db(value):
            return round(float(20 * np.log10(max(value, 1e-6))), 1)

        quiet = np.concatenate(self.rms or [np.empty(0)]) < 0.005  # about -46 dBFS
        silences, begin = [], None
        for index, is_quiet in enumerate(np.append(quiet, False)):
            if is_quiet and begin is None:
                begin = index
            elif not is_quiet and begin is not None:
                if index - begin >= 5:
                    silences.append((offset + begin / 10, offset + index / 10))
                begin = None
        return {"peak_dbfs": db(self.peak),
                "average_dbfs": db(np.sqrt(self.squares / max(self.count, 1))),
                "clipped_samples": self.clipped,
                "silences": silences}


class Picture:
    """Spectrogram with a bounded number of columns, whatever the length."""
    SIZE, LIMIT = 512, 2400

    def __init__(self):
        self.columns, self.per_column, self.waiting = [], 1, []
        self.window = np.hanning(self.SIZE).astype(np.float32)

    def add(self, block):
        for first in range(0, len(block), STEP):
            piece = block[first : first + self.SIZE]
            piece = np.pad(piece, (0, self.SIZE - len(piece)))
            self.waiting.append(np.abs(np.fft.rfft(piece * self.window)).astype(np.float32))
            if len(self.waiting) == self.per_column:
                self.columns.append(np.max(self.waiting, axis=0))
                self.waiting = []
                if len(self.columns) == self.LIMIT:  # halve the resolution
                    self.columns = [np.maximum(a, b) for a, b in
                                    zip(self.columns[::2], self.columns[1::2])]
                    self.per_column *= 2

    def save(self, target, offset, seconds):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        columns = self.columns + ([np.max(self.waiting, axis=0)] if self.waiting else [])
        power = 20 * np.log10(np.stack(columns, axis=1) + 1e-6)
        figure, axis = plt.subplots(figsize=(12, 4), dpi=100)
        axis.imshow(power, origin="lower", aspect="auto", cmap="magma",
                    extent=[offset, offset + seconds, 0, RATE / 2000],
                    vmin=power.max() - 80, vmax=power.max())
        axis.set_xlabel("seconds")
        axis.set_ylabel("kHz")
        figure.tight_layout()
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(target)
        plt.close(figure)


# ---------------------------------------------------------------- sounds

def ced_files():
    MODELS.mkdir(parents=True, exist_ok=True)
    for remote, local in (("model.onnx", "ced_tiny.onnx"), ("config.json", "ced_config.json")):
        target = MODELS / local
        if not target.exists():
            from urllib.request import urlretrieve
            print(f"downloading {local} ...", file=sys.stderr)
            part = target.with_name(target.name + ".part")
            urlretrieve(CED_URL + remote, part)
            part.replace(target)
    labels = json.loads((MODELS / "ced_config.json").read_text(encoding="utf-8"))["id2label"]
    return MODELS / "ced_tiny.onnx", [labels[str(i)] for i in range(len(labels))]


class Sounds:
    """Recognise sounds in 2 s windows that start 1 s apart."""

    def __init__(self, threshold=0.25, find=()):
        import onnxruntime as ort

        model, self.labels = ced_files()
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False  # hand memory back instead of hoarding it
        options.intra_op_num_threads = THREADS
        self.session = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.voice = [i for i, label in enumerate(self.labels)
                      if any(word in label.lower() for word in VOICE_WORDS)]
        self.threshold = threshold
        self.find = [i for i, label in enumerate(self.labels)
                     if any(word in label.lower() for word in find)]
        self.rest = np.empty(0, np.float32)
        self.index, self.events, self.open, self.matches = 0, [], {}, []
        self.has_voice = False

    def add(self, block, last=False):
        data = np.concatenate([self.rest, block])
        position = 0
        while len(data) - position >= WINDOW:
            self._window(data[position : position + WINDOW], WINDOW)
            position += HOP
        self.rest = data[position:]
        # The tail is only news when it holds audio that no window has covered yet.
        if last and len(self.rest) and (self.index == 0 or len(self.rest) > WINDOW - HOP):
            self._window(np.pad(self.rest, (0, WINDOW - len(self.rest))), len(self.rest))

    def _window(self, piece, length):
        start, end = self.index, self.index + length / RATE
        self.index += 1
        if np.sqrt(np.mean(piece**2)) < 0.003:  # the model invents sounds in silence
            scores = np.zeros(len(self.labels))
        else:
            scores = self.session.run(None, {self.input: piece[None]})[0][0]
            if scores.min() < 0 or scores.max() > 1:
                scores = 1 / (1 + np.exp(-scores))
        if self.voice and scores[self.voice].max() >= 0.1:
            self.has_voice = True
        for i in self.find:
            if scores[i] >= 0.05:
                self.matches.append((float(start), end, self.labels[i], float(scores[i])))
        found = {int(i): float(scores[i]) for i in np.argsort(scores)[::-1][:4]
                 if scores[i] >= self.threshold}
        for label in list(self.open):
            if label not in found:
                self.events.append(self.open.pop(label))
        for label, score in found.items():
            event = self.open.setdefault(label, [float(start), end, score, self.labels[label]])
            event[1], event[2] = end, max(event[2], score)

    def result(self, offset):
        """Lines of (start, end, [(label, score), ...]), sounds with equal times together."""
        lines = {}
        for start, end, score, label in sorted(self.events + list(self.open.values())):
            lines.setdefault((start, end), []).append((label, score))
        merged = []
        for (start, end), found in lines.items():
            specific = [item for item in found if item[0] not in VAGUE] or found
            merged.append((start + offset, end + offset,
                           sorted(specific, key=lambda item: -item[1])))
        return merged


# ---------------------------------------------------------------- speech

def quiet_cut(audio):
    """A quiet spot in the last 10 s, so that no word is cut in half."""
    first = max(len(audio) - 10 * RATE, 0) // STEP
    frames = audio[: len(audio) // STEP * STEP].reshape(-1, STEP)[first:]
    if not len(frames):
        return len(audio)
    return (first + int(np.argmin(np.mean(frames**2, axis=1)))) * STEP + STEP // 2


def choose_model(wanted, free, cores, seconds):
    """Pick the Whisper model that suits this machine and recording."""
    if wanted != "auto":
        return wanted, "chosen by you"
    if free is not None and free < 700:
        return "tiny", f"only {free:.0f} MB memory free"
    if free is not None and free < 1500:
        return "base", f"only {free:.0f} MB memory free"
    if cores < 4:
        return "base", f"only {cores} processor threads"
    if cores < 8 and seconds and seconds > 600:
        return "base", "long recording on a modest processor"
    return "small", "enough memory and processor"


def specs():
    free, cores = free_ram_mb(), os.cpu_count() or 2
    model, why = choose_model("auto", free, cores, None)
    memory = "unknown" if free is None else f"{free:.0f} MB"
    return (f"processor threads: {cores} (hear uses {THREADS})\n"
            f"free memory: {memory}\n"
            f"Whisper model right now: {model} ({why})")


def transcribe(path, start, end, size, language, words):
    from faster_whisper import WhisperModel

    model = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=THREADS)
    segments, carry, offset = [], np.empty(0, np.float32), start
    stream = blocks(path, start, end, SPEECH_CHUNK)
    block = next(stream, None)
    while block is not None:
        following = next(stream, None)
        audio = np.concatenate([carry, block])
        cut = len(audio) if following is None else quiet_cut(audio)
        piece, carry = audio[:cut], audio[cut:]
        found, info = model.transcribe(
            piece, language=language, beam_size=1, vad_filter=True,
            word_timestamps=words, condition_on_previous_text=False,
            temperature=(0.0, 0.4))  # one retry: repetition must not cost minutes
        for segment in found:
            segments.append({"start": round(offset + segment.start, 2),
                             "end": round(offset + segment.end, 2),
                             "text": segment.text.strip(),
                             "uncertain": segment.avg_logprob < -0.9})
            if words:
                segments[-1]["words"] = [
                    [round(offset + w.start, 2), w.word.strip()] for w in segment.words]
        if language is None and segments and info.language_probability > 0.5:
            language = info.language  # keep one language for the rest of the file
        offset += len(piece) / RATE
        block = following
    del model
    gc.collect()
    return {"model": size, "language": language, "segments": segments}


# ---------------------------------------------------------------- report

def clock(seconds):
    total = int(round(seconds * 10))
    hours, total = divmod(total, 36000)
    minutes, total = divmod(total, 600)
    head = f"{hours}:{minutes:02d}" if hours else str(minutes)
    return f"{head}:{total / 10:04.1f}"


def subtitles(segments):
    def stamp(seconds):
        ms = int(round(seconds * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    return "".join(f"{n}\n{stamp(s['start'])} --> {stamp(s['end'])}\n{s['text']}\n\n"
                   for n, s in enumerate(segments, 1))


def analyse(path, args):
    find = [word.strip().lower() for word in (args.find or "").split(",") if word.strip()]
    levels = Levels()
    sounds = None if args.no_sounds else Sounds(args.threshold, find)
    picture = Picture() if args.picture else None

    stream = blocks(path, args.start, args.end)
    block = next(stream, None)
    if block is None:
        raise ValueError("no audio in the chosen range")
    while block is not None:
        following = next(stream, None)
        levels.add(block)
        if sounds:
            sounds.add(block, last=following is None)
        if picture:
            picture.add(block)
        block = following

    seconds = levels.count / RATE
    report = {"file": Path(path).name, "start": args.start, "seconds": round(seconds, 2),
              "level": levels.result(args.start)}
    print(f"# {report['file']}: {clock(seconds)} of audio")
    level = report["level"]
    quiet = [f"{clock(a)}-{clock(b)}" for a, b in level["silences"]]
    more = f" (+{len(quiet) - 40} more)" if len(quiet) > 40 else ""
    print(f"\n## Level\npeak {level['peak_dbfs']} dBFS, average {level['average_dbfs']} dBFS, "
          f"clipped samples {level['clipped_samples']}")
    print("silences: " + (", ".join(quiet[:40]) or "none of 0.5 s or longer") + more)

    voice = True
    if sounds:
        voice = sounds.has_voice
        report["sounds"] = sounds.result(args.start)
        print("\n## Sounds (model estimate; times are accurate to about 1 s)")
        for begin, stop, found in report["sounds"]:
            text = ", ".join(f"{label} ({score:.0%})" for label, score in found)
            print(f"{clock(begin)}-{clock(stop)}  {text}")
        if not report["sounds"]:
            print("nothing recognised above the threshold")
        if find:
            print(f"\n## Search: {', '.join(find)}")
            for begin, stop, label, score in sounds.matches:
                print(f"{clock(begin + args.start)}-{clock(stop + args.start)}  {label} ({score:.0%})")
            if not sounds.matches:
                print("not found" if sounds.find else "no sound class has such a name")
        del sounds
        gc.collect()

    if picture:
        picture.save(args.picture, args.start, seconds)
        print(f"\n## Spectrogram\n{Path(args.picture).resolve()}")

    if args.no_speech:
        return report
    if not voice and not args.force_speech:
        print("\n## Speech\nno voice detected, transcription skipped (--force-speech to try anyway)")
        return report
    part = (min(args.end or seconds + args.start, seconds + args.start) - args.start)
    model, why = choose_model(args.model, free_ram_mb(), os.cpu_count() or 2, part)
    speech = report["speech"] = transcribe(
        path, args.start, args.end, model, args.language, args.words)
    print(f"\n## Speech (language {speech['language'] or 'unclear'}, Whisper {model}: {why})")
    for segment in speech["segments"]:
        doubt = "  [uncertain]" if segment["uncertain"] else ""
        print(f"{clock(segment['start'])}-{clock(segment['end'])}  {segment['text']}{doubt}")
        if args.words:
            print("    " + " | ".join(f"{clock(t)} {w}" for t, w in segment["words"]))
    if not speech["segments"]:
        print("no speech found")
    return report


def parse(argv=None):
    parser = argparse.ArgumentParser(prog="hear", description=__doc__.split("\n")[0])
    parser.add_argument("file", nargs="?", help="audio or video file")
    parser.add_argument("--specs", action="store_true",
                        help="show what this machine can handle and stop")
    parser.add_argument("--language", help="for example nl or en; detected when left out")
    parser.add_argument("--model", default="auto",
                        help="auto, tiny, base, small, medium, large-v3-turbo")
    parser.add_argument("--start", type=float, default=0.0, help="start at this second")
    parser.add_argument("--end", type=float, help="stop at this second")
    parser.add_argument("--find", help="search for sounds by name, for example dog,laughter")
    parser.add_argument("--threshold", type=float, default=0.25,
                        help="minimum certainty for a sound (0 to 1)")
    parser.add_argument("--picture", help="save a spectrogram PNG here")
    parser.add_argument("--words", action="store_true", help="time stamp for every word")
    parser.add_argument("--srt", help="save subtitles here")
    parser.add_argument("--json", help="save the whole report here")
    parser.add_argument("--no-speech", action="store_true")
    parser.add_argument("--no-sounds", action="store_true")
    parser.add_argument("--force-speech", action="store_true",
                        help="transcribe even when no voice is detected")
    parser.add_argument("--version", action="version", version=f"hear {__version__}")
    args = parser.parse_args(argv)
    if not args.file and not args.specs:
        parser.error("give an audio or video file, or --specs")
    if args.start < 0 or (args.end is not None and args.end <= args.start):
        parser.error("--end must be later than --start, and --start cannot be negative")
    if args.find and args.no_sounds:
        parser.error("--find needs sound recognition, remove --no-sounds")
    if args.srt and args.no_speech:
        parser.error("--srt needs transcription, remove --no-speech")
    return args


def main(argv=None):
    args = parse(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    if args.specs:
        print(specs())
        return
    path = Path(args.file)
    if not path.is_file():
        sys.exit(f"file not found: {path}")
    try:
        report = analyse(path, args)
    except ValueError as error:
        sys.exit(f"cannot read {path.name}: {error}")
    except OSError as error:
        sys.exit(f"{error} (the first run needs internet to download the models)")
    if args.srt:
        segments = report.get("speech", {}).get("segments", [])
        Path(args.srt).write_text(subtitles(segments), encoding="utf-8")
        print(f"\nsubtitles: {Path(args.srt).resolve()}")
    if args.json:
        Path(args.json).write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"report: {Path(args.json).resolve()}")
    print(f"\n(peak RAM {peak_ram_mb():.0f} MB)")


if __name__ == "__main__":
    main()
