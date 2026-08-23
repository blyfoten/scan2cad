"""Semantic CAD Layerizer: assigns vector entities to architectural CAD layers and enriches rooms."""

from __future__ import annotations
from typing import Dict, Any, List, Optional
import cv2
import numpy as np

from scan2cad.models import (
    Wall,
    WallType,
    Room,
    Opening,
    OpeningType,
    ScaleInfo,
    FloorPlanData,
)


class SemanticLayerizer:
    """Classifies raw vector geometry into standardized architectural CAD layers."""

    LAYER_MAPPING = {
        "WALL_EXTERIOR": "A-WALL-EXTR",
        "WALL_INTERIOR": "A-WALL-INTR",
        "DOORS": "A-DOOR",
        "WINDOWS": "A-GLAZ",
        "ROOMS": "A-FLOR-ROOM",
        "FIXTURES": "A-EQPM-FIXT",
        "DIMENSIONS": "A-ANNO-DIMS",
    }

    def __init__(self, exterior_thickness_threshold_m: float = 0.18):
        self.exterior_thickness_threshold_m = exterior_thickness_threshold_m

    def classify_and_layerize(
        self,
        walls: List[Wall],
        openings: List[Opening],
        rooms: List[Room],
        scale: ScaleInfo,
    ) -> Dict[str, Any]:
        """Classifies walls into exterior envelope vs interior partitions and assigns CAD layer metadata."""
        exterior_walls: List[Wall] = []
        interior_walls: List[Wall] = []

        for wall in walls:
            if wall.thickness >= self.exterior_thickness_threshold_m:
                wall.wall_type = WallType.EXTERIOR
                exterior_walls.append(wall)
            else:
                wall.wall_type = WallType.INTERIOR
                interior_walls.append(wall)

        # Distinguish doors from windows
        doors: List[Opening] = [op for op in openings if op.opening_type == OpeningType.DOOR]
        windows: List[Opening] = [op for op in openings if op.opening_type == OpeningType.WINDOW]

        return {
            "exterior_walls": exterior_walls,
            "interior_walls": interior_walls,
            "doors": doors,
            "windows": windows,
            "rooms": rooms,
            "total_walls": len(walls),
            "total_openings": len(openings),
            "total_rooms": len(rooms),
        }
