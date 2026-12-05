from flask import Flask, jsonify, request, send_from_directory
import heapq
import math
import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
HTML_DIR = BASE_DIR
CSS_DIR = BASE_DIR
IMAGES_DIR = os.path.join(BASE_DIR, "images")

app = Flask(__name__)

CAMPUS_NODES = {
    "main_gate":   {"name": "Main Gate",        "lat": 17.315551, "lng": 76.833042, "image": "images/gate.jpeg"},
    "canara_bank": {"name": "Canara Bank",      "lat": 17.314940, "lng": 76.834240, "image": "images/bank.jpeg"},
    "clock_tower": {"name": "Clock Tower",      "lat": 17.315180, "lng": 76.834150, "image": "images/clock.jpeg"},
    "cse_dept":    {"name": "CSE Department",   "lat": 17.315572, "lng": 76.834229, "image": "images/cs.jpeg"},
    "library":     {"name": "PDA Library",      "lat": 17.314671, "lng": 76.834770, "image": "images/lib.jpeg"},
    "mech_dept":   {"name": "Mechanical Dept",  "lat": 17.315307, "lng": 76.835831, "image": "images/mech.jpeg"},
    "ece_dept":    {"name": "Electronics Dept", "lat": 17.315637, "lng": 76.835071, "image": "images/ele.jpeg"},
    "civil_dept":  {"name": "Civil Dept",       "lat": 17.314975, "lng": 76.835164, "image": "images/civil.jpeg"},
    "canteen":     {"name": "College Canteen",  "lat": 17.314597, "lng": 76.835683, "image": "images/canteen.jpeg"},
}

CAMPUS_GRAPH = {
    "main_gate":   {"clock_tower": 130, "ece_dept": 220},
    "clock_tower": {"main_gate": 130, "canara_bank": 45, "cse_dept": 40, "ece_dept": 110},
    "canara_bank": {"clock_tower": 45, "library": 90, "civil_dept": 110},
    "cse_dept":    {"clock_tower": 40, "ece_dept": 80, "civil_dept": 120},
    "library":     {"canara_bank": 90, "civil_dept": 60, "canteen": 110},
    "ece_dept":    {"main_gate": 220, "clock_tower": 110, "cse_dept": 80, "mech_dept": 120},
    "civil_dept":  {"canara_bank": 110, "cse_dept": 120, "library": 60, "canteen": 80},
    "mech_dept":   {"ece_dept": 120, "canteen": 140},
    "canteen":     {"civil_dept": 80, "library": 110, "mech_dept": 140},
}


def haversine_meters(node_a: str, node_b: str) -> float:
    """Straight-line distance in meters between two campus nodes (A* heuristic)."""
    a, b = CAMPUS_NODES[node_a], CAMPUS_NODES[node_b]
    radius_m = 6_371_000.0
    lat1, lon1 = math.radians(a["lat"]), math.radians(a["lng"])
    lat2, lon2 = math.radians(b["lat"]), math.radians(b["lng"])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    hav = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * radius_m * math.asin(math.sqrt(hav))


def astar_shortest_path(start: str, goal: str):
    """Returns (path_list, total_distance) using A* search."""
    if start not in CAMPUS_GRAPH or goal not in CAMPUS_GRAPH:
        return None, None
    if start == goal:
        return [start], 0

    open_heap = [(haversine_meters(start, goal), 0, start, [start])]
    best_g = {start: 0}

    while open_heap:
        _, g_cost, current, path = heapq.heappop(open_heap)
        if current == goal:
            return path, g_cost

        for neighbor, weight in CAMPUS_GRAPH.get(current, {}).items():
            tentative_g = g_cost + weight
            if tentative_g < best_g.get(neighbor, math.inf):
                best_g[neighbor] = tentative_g
                f_score = tentative_g + haversine_meters(neighbor, goal)
                heapq.heappush(open_heap, (f_score, tentative_g, neighbor, path + [neighbor]))

    return None, None


def find_all_paths(start: str, goal: str):
    """Finds simple paths for display as alternative routes."""
    results = []

    def dfs(current, path, visited, dist):
        if current == goal:
            results.append({"path": list(path), "distance": dist})
            return
        for nxt, w in CAMPUS_GRAPH.get(current, {}).items():
            if nxt not in visited:
                visited.add(nxt)
                path.append(nxt)
                dfs(nxt, path, visited, dist + w)
                path.pop()
                visited.remove(nxt)

    dfs(start, [start], {start}, 0)
    results.sort(key=lambda item: item["distance"])
    return results


@app.route("/")
def index():
    return send_from_directory(HTML_DIR, "index.html")


@app.route("/style.css")
def serve_root_css():
    return send_from_directory(CSS_DIR, "style.css")


@app.route("/css/<path:filename>")
def serve_css(filename):
    return send_from_directory(CSS_DIR, filename)


@app.route("/images/<path:filename>")
def serve_images(filename):
    return send_from_directory(IMAGES_DIR, filename)


@app.route("/api/route", methods=["POST"])
def compute_route():
    data = request.get_json(silent=True) or {}
    start = data.get("start")
    dest = data.get("dest")

    optimal_path, optimal_dist = astar_shortest_path(start, dest)
    if not optimal_path:
        return jsonify({"error": "No route network found between selected points."}), 404

    all_paths = find_all_paths(start, dest)
    walk_minutes = round(optimal_dist / 80.0, 1)

    return jsonify({
        "algorithm": "A* (Haversine heuristic)",
        "optimal": {
            "path": optimal_path,
            "distance": optimal_dist,
            "walk_minutes": walk_minutes,
        },
        "alternatives": all_paths,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
