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
