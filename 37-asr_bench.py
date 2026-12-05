"""Score speech-to-text output for Hindi, Telugu and English: WER, CER and real-time factor.

Two modes:
  python asr_bench.py score refs.tsv hyps.tsv      # compare transcripts you already have
  python asr_bench.py run model_size audio_dir      # transcribe wav files with faster-whisper, then score
Both read reference text from <name>.txt next to audio, or from a TSV with `id<TAB>text` lines.
"""
import sys
import time
import unicodedata


def normalise(text):
    text = unicodedata.normalize("NFC", text).lower()
    keep = [c for c in text if c.isalnum() or c.isspace() or unicodedata.category(c).startswith("M")]
    return " ".join("".join(keep).split())


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref, hyp):
    r, h = normalise(ref).split(), normalise(hyp).split()
    return edit_distance(r, h) / max(len(r), 1)


def cer(ref, hyp):
    r, h = list(normalise(ref).replace(" ", "")), list(normalise(hyp).replace(" ", ""))
    return edit_distance(r, h) / max(len(r), 1)


def read_tsv(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if "\t" in line:
            k, v = line.rstrip("\n").split("\t", 1)
            out[k] = v
    return out


def score(refs, hyps):
    ids = [i for i in refs if i in hyps]
    rows = [(i, wer(refs[i], hyps[i]), cer(refs[i], hyps[i])) for i in ids]
    n = max(len(rows), 1)
    return rows, {"n": len(rows), "wer": sum(r[1] for r in rows) / n, "cer": sum(r[2] for r in rows) / n}


def report(rows, summary, extra=""):
    for i, w, c in rows:
        print(f"{i}\tWER={w:.3f}\tCER={c:.3f}")
    print(f"mean over {summary['n']}: WER={summary['wer']:.3f} CER={summary['cer']:.3f}{extra}")


def run(model_size, audio_dir):
    import glob
    import os
    import wave
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    refs, hyps, audio_s, wall = {}, {}, 0.0, 0.0
    for wav in sorted(glob.glob(os.path.join(audio_dir, "*.wav"))):
        key = os.path.splitext(os.path.basename(wav))[0]
        txt = os.path.splitext(wav)[0] + ".txt"
        if not os.path.exists(txt):
            continue
        refs[key] = open(txt, encoding="utf-8").read().strip()
        with wave.open(wav) as w:
            audio_s += w.getnframes() / w.getframerate()
        t0 = time.perf_counter()
        segs, _ = model.transcribe(wav)
        hyps[key] = " ".join(s.text for s in segs)
        wall += time.perf_counter() - t0
    rows, summary = score(refs, hyps)
    report(rows, summary, f" RTF={wall / max(audio_s, 1e-9):.2f}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "score":
        rows, summary = score(read_tsv(sys.argv[2]), read_tsv(sys.argv[3]))
        report(rows, summary)
    elif len(sys.argv) >= 4 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
