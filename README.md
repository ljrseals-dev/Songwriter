Here is an English README.md for the Songwriter engine:

```markdown
# Songwriter

Turn a song idea into a JSON file containing a `style_prompt` and original `lyrics`, using a local Hugging Face chat model.

The script generates:

- `style_prompt`: genre, instruments, vocal type, mood, and tempo
- `lyrics`: original lyrics with section tags such as `[verse]`, `[chorus]`, and `[bridge]`

## Requirements

- Python 3.9+
- `transformers>=4.45`
- `torch`
- `accelerate`

Install dependencies:

```bash
pip install "transformers>=4.45" torch accelerate
```

A GPU is recommended for larger models. The script uses device_map="auto" and torch_dtype="auto", so it will use available hardware automatically.

Usage

```bash
python songwriter.py "slow gospel song about coming home" -o song.json
```

Default output file:

```bash
python songwriter.py "slow gospel song about coming home"
# writes song.json
```

Choose a different Hugging Face chat model:

```bash
python songwriter.py "upbeat synth-pop song about summer" --model Qwen/Qwen2.5-7B-Instruct -o summer.json
```

Arguments

Argument Description Default
idea What the song should be about required
-o, --output Output JSON file path song.json
--model Hugging Face chat model name Qwen/Qwen2.5-7B-Instruct

Output format

The output is a JSON object with two string fields:

```json
{
  "style_prompt": "Slow gospel ballad with piano, organ, choir vocals, warm mood, 72 BPM.",
  "lyrics": "[verse]\n...\n\n[chorus]\n..."
}
```

The parser requires:

· A valid JSON object
· Non-empty style_prompt and lyrics strings
· At least one [verse] tag and one [chorus] tag in the lyrics

If the model returns an unusable response, the script retries up to 3 times.

How it works

1. Loads a text-generation pipeline from transformers.
2. Sends a system prompt instructing the model to return only a JSON object.
3. Sends the user's song idea.
4. Parses the first valid song object from the model response.
5. Writes the result to the output file and prints it to the terminal.

The system prompt asks the model not to copy existing lyrics or name real artists. The parser validates structure and section tags, but originality is not automatically verified.

Example

```bash
python songwriter.py "slow gospel song about coming home" -o song.json
```

Terminal output:

```text
Saved song.json

Slow gospel ballad with piano, organ, choir vocals, warm mood, 72 BPM.

[verse]
...
[chorus]
...
```

Notes

· The downloaded language model keeps its own license.
· Larger models require more memory and may run slowly on CPU.
· If the model does not return valid JSON after 3 attempts, the script exits with an error.
· The output file is created with parent directories if needed.

License

MIT License. Copyright (c) 2026 Lewis James Seals Jr.

```
