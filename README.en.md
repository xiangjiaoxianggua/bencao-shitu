# A quick intro from an actual human

Let me tell you what this thing is, as plainly and honestly as I can. Straight to the point.

We built this on Qwen3.5-0.8B. For a model with relatively few parameters, it came pretty close to GPT-6 Astra on our traditional Chinese medicine image test. (We found the images ourselves and wrote about a hundred questions to go with them.) That was Astra at its highest reasoning setting, with no token cap set and, of course, no tools. Just the model.

GPT-6.2 Astra still beat us. (His Majesty 6.2 genuinely scared me to tears.)

Here’s how we got it to work.

We put a routing layer around the Qwen3.5-0.8B backbone. Give it an image and a question, and it picks the experts for the job. (It can split the question up, so different models can answer different parts.) I grabbed ready-made models for recognizing traditional Chinese medicine images off the internet and adapted them a bit. A lot of them use CNNs or vision transformers. They’re small and pretty good at the specific job they were built for. (We stuck to models we could redistribute. If you find a stronger one for a particular task, just ask an AI to swap it in for you. Might give the whole thing a boost.)

Here’s roughly how it goes.

```text
Image + question in Chinese
│
├─ Single question: handle it directly
└─ Compound question: split it up and handle each part
   │
   ▼
Qwen3.5-0.8B
│  Extract features from the image and the current question
▼
Routing layer
│  Score the experts, then select them based on the task and their scores
▼
Selected experts examine the image
│
├─ Questions asking for herb names, text, counts, coordinates, etc.
│  └─ Fill in the answer directly from the experts’ results
│
├─ Open-ended question with usable expert results
│  └─ Send the image, question and expert results back to Qwen
│     └─ Qwen writes the answer
│
└─ No usable expert results
   └─ Leave this answer blank

Final output
├─ One question: return the answer directly
└─ Several parts: return the answers together, grouped by subquestion
```

You can dig through the details yourself, or get Doubao to sum it up for you.

—————————————————— The rest may have been written by AI ——————————————————

# Bencao Shitu

Bencao Shitu runs locally on a user-provided image and a Chinese question. A trained seven-domain router uses features from the frozen Qwen3.5-0.8B backbone to select visual experts. Outputs include material and plant names, visible tongue attributes, specimen boxes, frontal head-atlas landmarks, and printed label text.

## Run locally

Use Python 3.11. From `desktop`, install the dependencies and prepare the weights. Replace the image path and Chinese question with your own.

```sh
python -m pip install -r requirements.txt
python prepare.py
python -X utf8 recognize.py --list-experts
python -X utf8 recognize.py "your-photo.jpg" "你的中文问题" --trace
```

For offline model setup, extract the release attachments `desktop-qwen-0.8b.zip` and `desktop-experts.zip` into one cache and run `python prepare.py --cache /path/to/cache --offline`. Install the Python dependencies separately. The trace identifies which experts supplied each result. [Desktop instructions](desktop/README.md) · [Model sources and notices](MODEL_SOURCES.md)

The original code and trained router are licensed under AGPL-3.0-only. Third-party models and data-derived artifacts retain their respective terms. The repository provides a Chinese development prompt for implementing an Android client. [License](LICENSE) · [Android development prompt](docs/Android版开发提示词.md)
