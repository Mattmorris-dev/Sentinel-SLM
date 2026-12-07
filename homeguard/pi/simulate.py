#!/usr/bin/env python3
"""Fake ESP32 nodes for testing the hub without hardware.

    python3 simulate.py [hub_ip] [--cut back-door]

Sends one JSON line per node per second: a person walking up to the front
door, two people in the living room (one with vitals), and a sleeper in the
bedroom. --cut NODE leaves that node silent so you can see the cable-cut alarm.
"""
import json, math, socket, sys, time

hub = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "127.0.0.1"
cut = sys.argv[sys.argv.index("--cut") + 1] if "--cut" in sys.argv else None
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
seq = 0
t0 = time.time()
while True:
    t = time.time() - t0
    msgs = {
        "front-door": {"targets": [{"x": int(600 * math.sin(t / 4)), "y": int(2500 - (t * 150) % 2000), "v": -40}]},
        "back-door": {"targets": []},
        "living": {"targets": [{"x": -800, "y": 1500, "v": 0},
                               {"x": int(900 * math.sin(t / 3)), "y": 2600, "v": 25}],
                   "hr": 72 + 3 * math.sin(t / 5), "br": 15.2, "presence": True},
        "bedroom": {"targets": [{"x": 300, "y": 1200, "v": 0}], "hr": 58.0, "br": 12.1, "presence": True},
    }
    for node, m in msgs.items():
        if node == cut:
            continue
        m.update({"node": node, "seq": seq, "up": int(t), "link": "eth", "tamper": False})
        s.sendto(json.dumps(m).encode(), (hub, 5005))
    seq += 1
    time.sleep(1)
