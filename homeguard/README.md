# HomeGuard

Wired, jam-proof presence and vital-signs monitoring for your own home.
ESP32 nodes with mmWave radar report over Ethernet (or RS-485) to a Raspberry
Pi, which shows people on a live floor plan of the house and raises alerts.

No part of the sensor path uses radio, so a 2.4 GHz jammer can't blind it. A
cut or unplugged cable makes the node go silent, and silence is an alarm.

## Hardware

| part | what for |
|------|----------|
| Raspberry Pi 5 (8 GB) + M.2 HAT + SSD | hub, UI, event log |
| PoE switch + UPS | powers every node over its network cable; survives power cuts |
| WT32-ETH01 or Olimex ESP32-POE(-ISO) | one per sensor spot (Ethernet built in) |
| HLK-LD2450 24 GHz radar | positions of up to 3 people -> dots on the map |
| Seeed MR60BHA2 60 GHz radar (optional) | heart rate + breathing -> "extra heartbeat" check |
| MAX485 module (optional) | RS-485 for long cable runs instead of Ethernet |
| PoE IP cameras + person detector (optional) | camera head-counts to compare against radar |
| LTE modem on the Pi (optional) | alerts still reach your phone if WiFi/internet is down |

Wire each node's **tamper loop**: one spare pair in its cable, from `TAMPER_PIN`
to GND. If the cable is cut, the loop opens and the hub alarms at once.

## ESP32 node

Open `esp32/homeguard_node/homeguard_node.ino` in the Arduino IDE (ESP32 core
2.x or 3.x), edit the CONFIG block (node id, hub IP, board, radar pins), flash.
For the MR60BHA2, install Seeed's `Seeed_Arduino_mmWave` library and enable
`USE_MR60BHA2` (check its function names against the library version you get).

LD2450 wiring: radar TX -> `LD2450_RX`, radar RX -> `LD2450_TX`, 5 V, GND.

## Pi hub

```sh
cd homeguard/pi
nano config.json        # rooms (metres), nodes (position, facing, door/room)
python3 hub.py          # UI at http://<pi-ip>:8088/
python3 simulate.py     # test without hardware (add --cut back-door to see a cable alarm)
```

`config.json`:

- **rooms**: rectangles on the plan in metres (x, y = top-left corner).
- **nodes**: `x`, `y` = where the radar is mounted; `rot` = the direction it faces, in
  degrees clockwise from the top of the plan (0 up, 90 right, 180 down, 270 left);
  `role: "door"` for radars watching outside doors.
- **alert_command**: run on every alarm, e.g. `["/usr/local/bin/notify", "{text}"]`
  (an SMS script for the LTE modem, a siren relay, ntfy, ...).
- **node_ips**: optional allow-list so only your nodes can send data.
- **ui_token**: set one if the UI is reachable from more than your own LAN;
  open it as `http://<pi>:8088/?token=...`.
- **serial_ports**: RS-485 adapters, e.g. `["/dev/ttyUSB0"]` (needs `pip install pyserial`).

A camera person-detector reports head-counts with:

```sh
curl -X POST -d '{"room":"Living","persons":2}' http://<pi>:8088/api/camera
```

## Alerts

| alert | meaning |
|-------|---------|
| no signal | node silent for `offline_secs`: cable cut, unplugged, or power lost |
| tamper loop opened | the spare pair in that node's cable was broken |
| person at door | a door radar sees someone outside |
| N people but cameras see M | radar counts more people in a room than the cameras |
| N heartbeats but cameras see M | heart-rate radars count more people than the cameras |

Use it on your own property only. Don't aim sensors into neighbours' homes,
and check your local rules on recording people.
