import os, cv2, json
from dotenv import load_dotenv
load_dotenv()
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
img = cv2.imread("examples/input/villa-sandstrom-planritning.width-1000.jpg")
_, buf = cv2.imencode(".jpg", img)

prompt = """You are an expert AI CAD Structural Reconstruction Engineer.
Analyze this scanned architectural floor plan drawing. Extract the exact parametric structural CAD layout in normalized coordinates (0.0 to 1.0 relative to image width and height):

1. "exterior_boundary": Ordered list of [x, y] coordinates forming the outer perimeter closed polygon of the house.
2. "interior_walls": List of straight wall segment centerlines: [[[x1, y1], [x2, y2]], ...].
3. "doors": List of door openings: [{"center": [x, y], "width": float, "type": "single"|"double"}].
4. "windows": List of window openings: [{"center": [x, y], "width": float}].
5. "rooms": List of identified rooms: [{"name": str, "center": [x, y]}].

Ensure all wall lines are orthogonal (strictly horizontal or vertical) where applicable.
Respond strictly in JSON format."""

resp = client.models.generate_content(
    model="gemini-3.7-flash",
    contents=[prompt, types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg")],
    config=types.GenerateContentConfig(response_mime_type="application/json"),
)
data = json.loads(resp.text)
print("Keys extracted:", list(data.keys()))
print("Exterior boundary vertices count:", len(data.get("exterior_boundary", [])))
print("Interior walls count:", len(data.get("interior_walls", [])))
print("Doors count:", len(data.get("doors", [])))
print("Windows count:", len(data.get("windows", [])))
print("Rooms extracted:", [r["name"] for r in data.get("rooms", [])])
