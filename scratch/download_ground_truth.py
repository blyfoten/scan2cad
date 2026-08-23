import os
import urllib.request
import urllib.parse

base_url = "https://onlinedemo.cadviewer.com/cadviewer/content/drawings/dwg/"
files = [
    "1st floor architectural.dwg",
    "1st floor electrical.dwg",
    "1st floor lighting.dwg",
    "1st floor plan.dwg",
    "1st_floor_architectural.dwg",
    "Asbestos_drawing_01.dwg",
]

out_dir = os.path.abspath("examples/ground_truth")
os.makedirs(out_dir, exist_ok=True)

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

print(f"Downloading ground truth DWG files into: {out_dir}")
for f in files:
    encoded_name = urllib.parse.quote(f)
    file_url = base_url + encoded_name
    out_path = os.path.join(out_dir, f.replace(" ", "_"))
    
    print(f"Fetching {file_url} -> {out_path} ...")
    try:
        req = urllib.request.Request(file_url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp, open(out_path, "wb") as out_file:
            data = resp.read()
            out_file.write(data)
        size_kb = len(data) / 1024
        print(f"  [SUCCESS] {f} ({size_kb:.1f} KB)")
    except Exception as e:
        print(f"  [FAILED] {f}: {e}")

print("\nFiles in ground truth folder:")
for name in os.listdir(out_dir):
    p = os.path.join(out_dir, name)
    print(f" - {name} ({os.path.getsize(p)/1024:.1f} KB)")
