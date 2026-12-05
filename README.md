# indic-asr-bench

A small script to score speech-to-text output on Hindi, Telugu and English with WER, CER and real-time factor. It handles Indic scripts properly: Unicode NFC normalisation, and combining marks (matras) are kept so Devanagari and Telugu words are not shredded before scoring.

## Use

```bash
# 1. Score transcripts you already have (id<TAB>text per line)
python asr_bench.py score refs.tsv hyps_example.tsv

# 2. Transcribe a folder of .wav files that each have a matching .txt reference
pip install faster-whisper
python asr_bench.py run small ./my_audio
```

`run` uses faster-whisper on CPU with int8 and reports mean WER, CER and RTF (processing time divided by audio time).

## Tests

```bash
python -m pytest -q
```

## Limits

- No benchmark numbers are published here. The bundled `refs.tsv` and `hyps_example.tsv` are four hand-written sentences to show the format, not model output.
- Normalisation drops punctuation and lowercases Latin text only. It does not map spelling variants such as पांच and पाँच, so those count as errors. Add a normalisation table if that matters for your use.
- The `run` mode is untested in CI because it needs the model download and audio.
