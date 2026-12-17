---
inclusion: fileMatch
fileMatchPattern: "config.py"
---

# config.py Rules

`config.py` is the single source for paths and parameters. Stage scripts import it as `import config`.

- The values in this file change daily with the user's experiments. Do not change a value unless asked, do not report a current value as a mistake, and do not copy values into steering files.
- Keep the existing section headers (Global, Stage 1 to 4, Inference). Add new settings under the matching header.
- `SHARD_FEATURE_COLUMNS` lists the raw feature columns written to the shards. Update the comment above the list whenever the list changes. There is no normalization stats file to keep in sync.
- `VAL_RATIO` is set to `0.0` for inference-only conversion runs. Do not change it without asking.
- Do not add secrets or credentials to this file.
- Changing any setting that affects features or shards makes existing outputs stale. Mention which outputs need regeneration when you change one.
