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
python -m scan2cad.reading plan.pdf --model agy:gemini-4-neon-low --out out/     # .dxf, .dwg and .d2c.json per floor plan
python -m scan2cad.cad.convert plan.pdf out.dxf --no-ai                          # trace lines, no AI
python -m scan2cad.cad.convert saved.d2c.json out.dxf                            # saved plan to DXF, or DWG if you name it out.dwg
```

In the web app you can compare the plan with the drawing, edit walls, openings and dimensions, download DXF, DWG or
`.d2c.json`, and open a saved `.d2c.json` again. Plans read by AI are fully constrained: change one dimension and the rest of the plan follows. The Constraints layer
shows what holds the plan together. "Correct with AI agent" lets a model compare the plan with the drawing
and correct it; Undo takes back the whole run. Layers are named `A-VAGG-YTTER`, `A-DORR`, `A-FONSTER` and so on.
DWG files are in AutoCAD 2000 format and hold the same as the DXF. If you edit a dimension in a DWG, the CAD program
redraws it in the Standard dimension style with 2.5 mm text; set that style's overall scale (DIMSCALE) to 100 first.

Every drawing you open and every change you make is saved automatically. "Recent drawings" lists them, to open, rename or delete, and
"Save a copy" keeps the plan as it is while you go on in the copy. Undo steps are not saved. The drawings are in `data/user/drawings`,
or in the folder `SCAN2CAD_DATA` names; with Docker they are in the volume `drawings`, which stays when the app is rebuilt.
Everyone who can open the web app sees the same drawings.

"3D view" shows the plan as a house without a roof, with sunlight, soft shadows and light that bounces between the rooms. Drag
to look around, scroll to zoom, and change the heights of walls, doors and windows, which a floor plan does not tell.
Your browser's graphics card does the work through WebGPU: a clean picture within a minute on a laptop, a finer one after some minutes. Without
WebGPU you get a simpler picture.

"Download STEP" in the 3D view gives the walls with their door and window openings, and the floor, as solids for other CAD programs,
with the heights shown there. "SolidCraft" gives the same as a SolidCraft design to go on working in, where the heights are parameters. Doors, windows and fixtures themselves are not in it. It needs
[SolidCraft](https://github.com/tangency-labs/solidcraft): set `SOLIDCRAFT_CLI` to the path of its command line program, tested with
version 0.81.0. In Docker, mount the program's folder read-only.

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
