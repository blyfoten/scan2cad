"""Prompts for the two reading steps. {space} describes the coordinate system, which differs by model."""

SHEET = """This is a drawing sheet from a building project. List each separate drawing on it.

For each drawing give its title, what kind it is, and a box around the drawing itself including its
dimension lines. Leave out title blocks, legends, notes and north arrows. Use floor_plan for any plan
view cut through walls, including foundation, electrical, heating and ventilation plans that show the walls.
If the sheet holds no drawing, only text or tables, return one entry of kind table.
scale_denominator is the number after "1:" in the scale note that applies to the floor plans (50 for 1:50),
or null if there is none. If different paper sizes have different scales, use the one for the largest paper.

{space}"""

PHOTO = """This image is a scan, a screenshot or a photo of a drawing sheet. It will be turned upright and, if it
is a photo of paper, flattened.

text_top_points: which way the tops of the letters point in the image, for most of the text on the sheet and
in the title block. up means the text already reads normally.
paper_corners: only for a photo of a paper sheet, the four corners of the paper in the image, clockwise. If a
corner is just outside the photo, give the image corner nearest to it. Leave the list empty for a scan or a
screenshot, or when the photo shows only part of the sheet.
paper_size: the paper format printed on the sheet, or unknown. Do not guess it.

{space}"""

PLAN = """This image shows one floor plan. Read its geometry so it can be rebuilt exactly in CAD.
{title}
Software will move each edge you give onto the nearest drawn line, so being on the right line matters more
than the last pixel. Follow wall lines only. Ignore pipes, cables, ducts, furniture, cabinets, dimension
lines, roof edges, terraces and text that cross or sit near the walls.

outline: the outer face of the exterior walls, corner by corner, in order. Run straight past doors and windows.
rooms: every enclosed space, traced along the inner wall faces, corner by corner. Run straight past doors and
windows. Include closets, shafts and stairwells. Where two named spaces are open to each other with no wall
between them, let their polygons meet along a shared edge at the opening, leaving no gap. Where a wall
separates two rooms, the gap between their polygons is exactly the wall thickness. A room that wraps around
a corner needs all of its corners. printed_area_m2 is the area printed in the room, or null.
free_walls: walls that stand inside a room or stick out into it, such as half walls, wall stubs and
screens, each as its own polygon. Do not repeat walls that already lie between two rooms.
openings: every door, window and wall opening. jamb_a and jamb_b are the two ends of the opening along the
wall, in the middle of the wall thickness. For a door use the outer edges of its frame, not the swing.
Windows side by side are separate openings.
dimensions: up to 12 of the longest printed dimensions, with the points on the building they measure
between. Convert values to mm. Leave the list empty if no dimensions are printed.

{space}"""

RETRY = """You read this floor plan earlier. Your reading was drawn on the image: red is the outline, blue the
rooms, orange free walls, green openings. Automatic checks found these problems:

{problems}

Look at the drawing again and return the complete corrected reading, not only the changed parts. If a printed
number was misread, correct the number. If you are sure an item is right as it was, keep it.

Your earlier reading:
{previous}

{instructions}"""

PIXELS = "Give all coordinates as absolute pixels in this {w} x {h} image, with the origin at the top left."
PER_MILLE = "Give all coordinates scaled to 0-1000, where x runs left to right across the width and y runs top to bottom down the height."
