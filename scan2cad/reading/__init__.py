"""AI-led reading of floor plan sheets.

A vision model says *what* is drawn (rooms, walls, openings, dimensions) and roughly where. Ordinary
code then measures: it moves every edge onto the nearest real line, works out the scale, and checks
the result against the numbers printed on the drawing. Failures go back to the model once.
"""
