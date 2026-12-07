#!/usr/bin/env python3
"""HomeGuard hub — runs on the Pi. Python 3 standard library only.

Collects JSON lines from the wired ESP32 nodes (UDP, and RS-485 serial if
pyserial is installed), places people on the house plan, raises alerts, and
serves a live floor-plan UI.

    python3 hub.py [config.json]          UI at http://<pi>:8088/

Alerts:
  node silent   no heartbeat for offline_secs -> cable cut, unplugged or power lost
  tamper        a node's tamper loop opened
  door          someone in front of a 'door' node
  extra person  radars see more people in a room than the cameras count
  extra heart   more heartbeats in a room than the cameras count

Cameras: a person detector (e.g. on the Hailo HAT) POSTs
  {"room": "Living", "persons": 2, "camera": "cam1"}  to /api/camera
"""
import json, math, os, socket, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "config.json")
CFG = json.load(open(CFG_PATH))
NODES = {n["id"]: n for n in CFG["nodes"]}
ROOMS = CFG.get("rooms", [])
OFFLINE = float(CFG.get("offline_secs", 5))
LOG = os.path.join(HERE, CFG.get("event_log", "events.jsonl"))

lock = threading.Lock()
live = {}          # node id -> {"t": last seen, "msg": last message}
cams = {}          # room -> {"persons": n, "t": time}
events = []        # newest last
active = {}        # alert key -> since (so each alert fires once until it clears)


# ------------------------------------------------------------------ geometry
def to_world(node, x_mm, y_mm):
    """Radar-relative (x right, y forward, mm) -> plan coords (m).
    node rot = direction the radar faces, degrees clockwise from plan 'up'."""
    th = math.radians(node.get("rot", 0))
    fx, fy = math.sin(th), -math.cos(th)          # forward
    rx, ry = math.cos(th), math.sin(th)           # right
    x, y = x_mm / 1000.0, y_mm / 1000.0
    return node["x"] + x * rx + y * fx, node["y"] + x * ry + y * fy


def room_at(px, py):
    for r in ROOMS:
        if r["x"] <= px <= r["x"] + r["w"] and r["y"] <= py <= r["y"] + r["h"]:
            return r["name"]
    return "outside"


# ------------------------------------------------------------------ alerts
def raise_alert(key, level, text):
    now = time.time()
    if key in active:
        return
    active[key] = now
    ev = {"t": now, "level": level, "text": text}
    events.append(ev)
    del events[:-200]
    try:
        with open(LOG, "a") as f:
            f.write(json.dumps(ev) + "\n")
    except OSError:
        pass
    cmd = CFG.get("alert_command")            # e.g. ["/usr/local/bin/notify", "{text}"]
    if cmd and level != "info":
        try:
            subprocess.Popen([c.replace("{text}", text) for c in cmd])
        except OSError as e:
            print("alert_command failed:", e, file=sys.stderr)
    print(time.strftime("%H:%M:%S"), level.upper(), text, flush=True)


def clear_alert(key):
    active.pop(key, None)


def snapshot():
    """Current people/vitals per room plus node status (caller holds lock)."""
    now = time.time()
    people, nodes, hearts = [], [], {}
    for nid, node in NODES.items():
        st = live.get(nid)
        age = now - st["t"] if st else None
        online = age is not None and age < OFFLINE
        msg = st["msg"] if st else {}
        nodes.append({"id": nid, "name": node.get("name", nid), "role": node.get("role", "room"),
                      "x": node["x"], "y": node["y"], "rot": node.get("rot", 0),
                      "online": online, "age": None if age is None else round(age, 1),
                      "tamper": bool(msg.get("tamper")), "link": msg.get("link"),
                      "hr": msg.get("hr") if online else None, "br": msg.get("br") if online else None})
        if not online:
            continue
        for t in msg.get("targets", []):
            wx, wy = to_world(node, t.get("x", 0), t.get("y", 0))
            people.append({"x": round(wx, 2), "y": round(wy, 2), "node": nid,
                           "room": room_at(wx, wy), "moving": abs(t.get("v", 0)) > 10})
        if msg.get("hr"):
            room = node.get("room") or room_at(node["x"], node["y"])
            hearts[room] = hearts.get(room, 0) + 1
    rooms = {}
    for p in people:
        rooms[p["room"]] = rooms.get(p["room"], 0) + 1
    camera = {r: c["persons"] for r, c in cams.items() if now - c["t"] < 10}
    return {"t": now, "people": people, "nodes": nodes, "radar_counts": rooms,
            "heart_counts": hearts, "camera_counts": camera}


def rules_loop():
    while True:
        time.sleep(1)
        with lock:
            s = snapshot()
            for n in s["nodes"]:
                k = "silent:" + n["id"]
                if not n["online"]:
                    raise_alert(k, "alarm", f"{n['name']}: no signal (cable cut, unplugged or power lost)")
                else:
                    clear_alert(k)
                k = "tamper:" + n["id"]
                if n["tamper"]:
                    raise_alert(k, "alarm", f"{n['name']}: tamper loop opened")
                else:
                    clear_alert(k)
            for n in s["nodes"]:
                if n["role"] != "door":
                    continue
                at_door = [p for p in s["people"] if p["node"] == n["id"]]
                k = "door:" + n["id"]
                if at_door:
                    raise_alert(k, "warn", f"Person at {n['name']}")
                else:
                    clear_alert(k)
            for room, seen in s["camera_counts"].items():
                for kind, counts, word in (("person", s["radar_counts"], "people"),
                                           ("heart", s["heart_counts"], "heartbeats")):
                    k = f"extra-{kind}:{room}"
                    if counts.get(room, 0) > seen:
                        raise_alert(k, "alarm", f"{room}: {counts[room]} {word} but cameras see {seen}")
                    else:
                        clear_alert(k)


# ------------------------------------------------------------------ inputs
def accept(msg):
    nid = msg.get("node")
    if nid not in NODES:
        return
    with lock:
        live[nid] = {"t": time.time(), "msg": msg}


def udp_loop():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind((CFG.get("udp_bind", "0.0.0.0"), int(CFG.get("udp_port", 5005))))
    allowed = set(CFG.get("node_ips", []))   # optional allow-list of node IPs
    while True:
        data, addr = s.recvfrom(2048)
        if allowed and addr[0] not in allowed:
            continue
        try:
            accept(json.loads(data.decode("utf-8", "replace")))
        except ValueError:
            pass


def serial_loop(port):
    try:
        import serial  # pyserial
    except ImportError:
        print("pyserial not installed; RS-485 port", port, "ignored", file=sys.stderr)
        return
    while True:
        try:
            with serial.Serial(port, 115200, timeout=2) as ser:
                for line in ser:
                    try:
                        accept(json.loads(line.decode("utf-8", "replace")))
                    except ValueError:
                        pass
        except OSError as e:
            print("serial", port, e, file=sys.stderr)
            time.sleep(3)


# ------------------------------------------------------------------ web
UI = open(os.path.join(HERE, "ui.html"), "rb").read()
TOKEN = CFG.get("ui_token", "")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _ok(self):
        if not TOKEN:
            return True
        q = parse_qs(urlparse(self.path).query)
        if q.get("token", [""])[0] == TOKEN or self.headers.get("X-Token") == TOKEN:
            return True
        self.send_error(403)
        return False

    def _send(self, body, ctype="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._ok():
            return
        path = urlparse(self.path).path
        if path == "/":
            self._send(UI, "text/html; charset=utf-8")
        elif path == "/api/state":
            with lock:
                s = snapshot()
                s["events"] = events[-50:]
                s["rooms"] = ROOMS
                s["plan"] = CFG.get("plan", {"w": 12, "h": 10})
            self._send(json.dumps(s).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._ok():
            return
        if urlparse(self.path).path != "/api/camera":
            self.send_error(404)
            return
        try:
            n = min(int(self.headers.get("Content-Length", 0)), 4096)
            d = json.loads(self.rfile.read(n))
            with lock:
                cams[str(d["room"])] = {"persons": int(d["persons"]), "t": time.time()}
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        self._send(b'{"ok":true}')


def main():
    threading.Thread(target=udp_loop, daemon=True).start()
    for port in CFG.get("serial_ports", []):
        threading.Thread(target=serial_loop, args=(port,), daemon=True).start()
    threading.Thread(target=rules_loop, daemon=True).start()
    host, port = CFG.get("ui_bind", "0.0.0.0"), int(CFG.get("ui_port", 8088))
    print(f"HomeGuard hub: UI on http://{host}:{port}/  nodes on UDP {CFG.get('udp_port', 5005)}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
