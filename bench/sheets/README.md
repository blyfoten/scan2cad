# Generated test drawings

Invents houses, draws them as real sheets, and then ruins the paper. Because we drew them, the truth is exact.

```bash
python -m bench.sheets.make --out bench/cases/sheets --count 12 --seed 1      # 12 buildings, 72 drawings, under a minute
python -m bench.sheets.make --count 3 --only binder --overlay                 # also show the true walls on top
python -m realbench.run --sheets bench/cases/sheets/sheets.json --model agy:gemini-4-neon-low --jobs 6
python -m realbench.run --sheets bench/cases/sheets/sheets.json --name tracing \
    --command "python -m scan2cad.cad.convert {input} {output} --no-ai"
```

The same seed gives the same drawings, so nothing generated is kept in git. All names in them are made up.
Report these scores apart from the real-sheet scores: they show what a reader can not cope with, not how good
it is on real work.

## One building, six conditions

| Name | What it is |
| --- | --- |
| `print` | Vector PDF. "Fit to page" may shrink it, width and height are stretched differently (up to 1.6 %), and coordinates land on the printer's 150, 300 or 600 dpi grid |
| `web` | The PDF as a small JPEG |
| `scan` | Office scan: askew, uneven feed, dust lines, noise, JPEG |
| `copy` | Copy of a copy: pure black and white, specks, broken thin lines, dark blotches |
| `folded` | Phone photo of a folded and creased sheet on a desk |
| `binder` | Phone photo from the side of a sheet that curves up out of a ring binder |

The last five are all made from the PDF, so its size errors are in them too. The score per condition shows which
step a reader stumbles on.

The buildings vary in layout, wall construction and size, and in language and units (Swedish, British, American
feet and inches). The sheets vary in how walls, doors and dimensions are drawn, lettering, scale, colour, furniture and
installations (power, lighting, drains, underfloor heating, ventilation). Some look drawn by hand, some are blueprints.

## Results (2026-12-28)

Mean wall F1 at 50 mm. The AI reader is `agy:gemini-4-neon-low` with `--looks 1`. "Before" and "after" are the measuring
code before and after it learned to flatten paper, scored on the same saved model answers.

| `--count 12 --seed 1` | print | web | scan | copy | folded | binder |
| --- | --- | --- | --- | --- | --- | --- |
| Line tracing (`scan2cad.cad.convert --no-ai`) | 0.44 | 0.24 | 0.20 | 0.15 | 0.24 | 0.15 |
| AI reader, before | 0.67 | 0.72 | 0.63 | 0.60 | 0.65 | 0.48 |
| AI reader, after | 0.94 | 0.95 | 0.96 | 0.77 | 0.90 | 0.93 |

Tracing was run on all 12 sheets per condition; the AI reader on all 12 for `folded` and `binder`, and on plans 00 to 05
for the rest. The code was improved while looking at this set, so these numbers flatter it. A set it had not seen, except that the last
row fixes a fault found on it:

| `--count 8 --seed 77` | scan | folded | binder |
| --- | --- | --- | --- |
| AI reader, before | 0.69 | 0.52 | 0.43 |
| AI reader, after | 0.94 | 0.84 | 0.82 |
| AI reader, after, and plans skewed by a misplaced paper corner squared up | 0.94 | 0.86 | 0.91 |
| The same answers, with the folds' height worked out and the paper corners moved onto the paper's edges | - | 0.89 | 0.96 |

## Whose mistake is it?

`oracle.py` answers in the model's place, from the truth, with as much noise as you ask for. What is still wrong then
is the fault of our own code. It costs no model quota, and it also reports how flat the paper came out.

```bash
python -m bench.sheets.oracle --noise 1 --only folded --only binder
```

## Files

- `drawings/` is what a reader gets. `sheets.json` lists it, in the format of `realbench/sheets.json`.
- `references/NAME.json` is the truth that `realbench` scores against.
- `truth/NAME.dxf` is the undamaged drawing with every layer; `truth/NAME.d2c.json` opens in the web app.
- `truth/NAME.json` has the plan, the settings, and every text, dimension, symbol and piece of furniture with its position.
  Nothing scores those yet. It also says where each point of the building ended up in each picture: `make.locate()`.

## Code

`house.py` invents the building, `content.py` draws it (`symbols.py` has the furniture), `drawing.py` writes DXF and PDF,
`damage.py` does the scanning and photographing, `make.py` ties it together. Every effect that moves ink is a `Warp`, a
function from paper to picture; `tests/test_sheets.py` checks that it matches the picture to 1.5 px.

Not covered: angled and curved walls, several plans on a sheet, sections and elevations, real handwriting.
The fonts in `fonts/` are under the SIL Open Font License.
