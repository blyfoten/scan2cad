# scan2cad

Turns scanned, photographed or printed floor plans into scaled, layered DXF files and into editable parametric
plans (`.d2c.json`) that remember walls, openings, rooms and dimensions.

A vision model says what is on the sheet: rooms, walls, openings, printed dimensions. Code then moves every edge
onto the drawn lines, works out the scale, checks room areas against the printed ones, and makes the printed
dimensions exact. The model sees the checks that failed and gets one more try.

On twelve real sheets the walls score a mean F1 of 0.87 at 50 mm, against 0.22 for tracing lines without AI.
Ten of those sheets show the same house, so see [realbench](realbench/README.md) for what that does and does not say.

## Install

```bash
pip install -r requirements.txt
```

For reading with AI, sign in to the Antigravity CLI (`agy`) or Claude Code, or install `google-genai` or
`anthropic` and set that provider's API key. The drawing is sent to the provider you choose. Without a model,
the web app can still trace lines on your computer.

## Use

```bash
python -m scan2cad.cad.web                      # web app at http://127.0.0.1:8765
python -m scan2cad.reading plan.pdf --model agy:gemini-4-neon-low --out out/     # .dxf and .d2c.json per floor plan
python -m scan2cad.cad.convert plan.pdf out.dxf --no-ai                          # trace lines, no AI
python -m scan2cad.cad.convert saved.d2c.json out.dxf                            # saved plan to DXF
```

In the web app you can compare the plan with the drawing, edit walls, openings and dimensions, download DXF or
`.d2c.json`, and open a saved `.d2c.json` again. DXF layers are named `A-VAGG-YTTER`, `A-DORR`, `A-FONSTER` and so on.
DWG is not written directly; open the DXF in a CAD program and save it as DWG.

## Test

```bash
python -m pytest tests/ -q
python -m realbench.run --drawings DIR --model agy:gemini-4-neon-low             # real sheets, not in this repository
python -m bench.sheets.make --count 12                                          # generated sheets, clean to badly photographed
python -m bench.synth --count 12 --seed 1 && python -m bench.run --converter scan2cad.cad.convert:convert
```

## The first pipeline

`scan2cad/pipeline.py`, `scan2cad.cli`, `scan2cad.ui.app` and `scan2cad/self_improvement/` are the original
converter. They still run and are tested, but nothing above uses them. Removing them is a later step.
