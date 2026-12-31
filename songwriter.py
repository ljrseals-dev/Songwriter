# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Lewis James Seals Jr.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Turn a song idea into a {"style_prompt", "lyrics"} JSON file using a local LLM.

    pip install "transformers>=4.45" torch accelerate
    python songwriter.py "slow gospel song about coming home" -o song.json
    python infer.py --model-dir ./checkpoint --input song.json

The downloaded language model keeps its own license.
"""

import argparse
import json
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SYSTEM = """You are a songwriter. Reply with one JSON object and nothing else, with two string keys:
"style_prompt": one or two sentences naming genre, instruments, vocal type, mood and tempo in BPM.
"lyrics": original lyrics, each section starting with a tag such as [verse], [chorus] or [bridge],
with lines separated by newlines. Include at least one [verse] and one [chorus].
Do not copy existing lyrics or name real artists."""


def parse_song(text: str) -> dict[str, str]:
    """Return the first valid song object in the model's reply."""
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            # strict=False accepts raw newlines inside the lyrics string.
            song, _ = json.JSONDecoder(strict=False).raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        keys = ("style_prompt", "lyrics")
        if all(isinstance(song.get(k), str) and song[k].strip() for k in keys):
            lyrics = song["lyrics"].lower()
            if "[verse]" in lyrics and "[chorus]" in lyrics:
                return {k: song[k].strip() for k in keys}
    raise ValueError("No valid song object in the reply")


def load_writer(model_name: str):
    from transformers import pipeline

    chat = pipeline("text-generation", model=model_name, torch_dtype="auto", device_map="auto")

    def write(idea: str) -> str:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": idea}]
        out = chat(messages, max_new_tokens=900, do_sample=True, temperature=0.8, top_p=0.95)
        return out[0]["generated_text"][-1]["content"]

    return write


def write_song(write, idea: str, attempts: int = 3) -> dict[str, str]:
    for _ in range(attempts):
        try:
            return parse_song(write(idea))
        except ValueError:
            pass
    raise SystemExit(f"The model did not return a usable song in {attempts} tries")


def main():
    parser = argparse.ArgumentParser(description="Write a song prompt with a local LLM")
    parser.add_argument("idea", help="What the song should be")
    parser.add_argument("-o", "--output", type=Path, default=Path("song.json"))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face chat model")
    args = parser.parse_args()

    song = write_song(load_writer(args.model), args.idea)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(song, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}\n\n{song['style_prompt']}\n\n{song['lyrics']}")


if __name__ == "__main__":
    main()
