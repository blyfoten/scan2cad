# Real-drawing benchmark

Scores plan readers on real sheets: a complete house set (electrical, ventilation, heating, foundation),
two clean scans, a small web image and a phone photo. `sheets.json` lists 18 sheets. Twelve of them have a
reference plan; the others test whether a reader recognises what kind of sheet it is looking at.

The drawings are **not** in this folder, because some show a private person's details. Point `--drawings` at
a folder that has them. Files are matched by checksum, and missing ones are skipped.

```bash
pip install -r requirements.txt          # plus google-genai or anthropic for the API models

# Vision models. Prefixes: agy, claude-code (signed-in commands), gemini, claude (API keys)
python -m realbench.run --drawings DIR --model claude-code:opus --model claude-code:sonnet

# Any other converter that writes DXF
python -m realbench.run --drawings DIR --name draw2cad --cwd ../draw2cad \
    --command "python -m draw2cad.convert {input} {output} --no-ai"
```

DXF files, JSON and `results.json` go to `realbench/runs/`. Model answers are kept in `.reading_cache/`, so
running again costs nothing.

## What the numbers mean

- **walls**: F1 at 50 mm. "Found" is the share of true wall faces with a drawn line within 50 mm, "right" is
  the share of drawn wall lines that are within 50 mm of a true face. Position on the page is free. Size is not.
- **doors, windows**: matched / true, and how many were drawn in total.
- **size**: how much too wide and too tall the result is, in mm.

## Reference plans

| Reference | Source | Check |
| --- | --- | --- |
| `house-foundation` | The printed dimension chains only | Every chain adds up; five room areas match the printed ones |
| `house-ground`, `house-upper` | Read at high zoom, snapped to the PDF lines | All eleven enclosed rooms match the printed areas |
| `villa` | Read at high zoom, snapped to ink; scale from room areas | 11 of 12 enclosed rooms match; `KLK 1` is 0.1 m² off |
| `example-ground` | Read at high zoom, snapped to ink | Matches the printed 13 400, 8 000 and 1 700 mm |

Rooms that are open to each other have no area check. The references were made with Claude, so treat a
surprising miss as a possible reference error and look at the drawing. The phone photo is scored against
`house-ground`, which shows the same house type; its paper is folded and seen at an angle.
