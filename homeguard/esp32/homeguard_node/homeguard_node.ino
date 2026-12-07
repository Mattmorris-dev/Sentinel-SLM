// HomeGuard node — wired (Ethernet/PoE) ESP32 sensor node.
//
// Reads a mmWave radar and reports to the Pi hub once a second (and on every
// radar update) as one JSON line over UDP. Optional: mirrors the same line on
// an RS-485 bus, and watches a tamper loop wire.
//
//   HLK-LD2450  (24 GHz): position (x, y) of up to 3 people   -> map dots
//   Seeed MR60BHA2 (60 GHz): heart rate + breathing           -> "extra heartbeat" check
//
// Boards: WT32-ETH01, Olimex ESP32-POE / ESP32-POE-ISO (LAN8720 PHY).
// Arduino IDE / arduino-cli, ESP32 core 2.x or 3.x. Edit the CONFIG block.
//
// The node never uses WiFi: a jammer cannot touch it. If its cable is cut or
// unplugged the hub notices the silence within a few seconds and alarms.

#include <Arduino.h>
#include <ETH.h>
#include <WiFiUdp.h>

// ============================== CONFIG ==============================
#define NODE_ID        "front-door"      // must match an id in the hub's config.json
#define HUB_IP         IPAddress(192, 168, 50, 2)
#define HUB_PORT       5005

// --- Ethernet board (pick one) ---
#define BOARD_WT32_ETH01
// #define BOARD_OLIMEX_POE

// --- radars (enable what is wired) ---
#define USE_LD2450                       // positions
#define LD2450_RX      5                 // ESP32 pin <- radar TX
#define LD2450_TX      17                // ESP32 pin -> radar RX
// #define USE_MR60BHA2                  // heart rate + breathing (needs Seeed_Arduino_mmWave library)
#define MR60_RX        14
#define MR60_TX        15

// --- optional extras ---
#define TAMPER_PIN     4                 // loop wire to GND; open circuit = tamper. -1 to disable
// #define USE_RS485                     // also send each line on an RS-485 bus
#define RS485_TX       33
#define RS485_DE       32                // driver-enable pin of the MAX485 module
// ===================================================================

#if defined(BOARD_WT32_ETH01)
  #define ETH_ADDR 1
  #define ETH_PWR  16
  #define ETH_MDC  23
  #define ETH_MDIO 18
  #define ETH_CLK  ETH_CLOCK_GPIO0_IN
#elif defined(BOARD_OLIMEX_POE)
  #define ETH_ADDR 0
  #define ETH_PWR  12
  #define ETH_MDC  23
  #define ETH_MDIO 18
  #define ETH_CLK  ETH_CLOCK_GPIO17_OUT
#else
  #error "pick a board in CONFIG"
#endif

#ifdef USE_MR60BHA2
  #include <Seeed_Arduino_mmWave.h>
  SEEED_MR60BHA2 mr60;
  HardwareSerial MR60Serial(2);
#endif

WiFiUDP udp;
uint32_t seq = 0;

struct Target { int16_t x, y, v; bool valid; };
Target targets[3];
uint32_t targetsAt = 0;                  // millis() of the last LD2450 frame
float heartRate = -1, breathRate = -1, hrDistance = -1;
bool humanPresent = false;
uint32_t vitalsAt = 0;

// ------------------------------------------------------------------ LD2450
#ifdef USE_LD2450
HardwareSerial LDSerial(1);
uint8_t ldBuf[30];
int ldLen = 0;

// LD2450 coordinates: bit 15 set = positive, clear = negative; rest = magnitude (mm, cm/s)
static int16_t ldDecode(uint16_t raw) {
  return (raw & 0x8000) ? (int16_t)(raw & 0x7FFF) : -(int16_t)(raw & 0x7FFF);
}

static bool ldPoll() {                   // true when a full frame was parsed
  bool got = false;
  while (LDSerial.available()) {
    uint8_t b = LDSerial.read();
    // sync on header AA FF 03 00
    static const uint8_t hdr[4] = {0xAA, 0xFF, 0x03, 0x00};
    if (ldLen < 4) {
      if (b == hdr[ldLen]) ldBuf[ldLen++] = b;
      else ldLen = (b == hdr[0]) ? (ldBuf[0] = b, 1) : 0;
      continue;
    }
    ldBuf[ldLen++] = b;
    if (ldLen < 30) continue;
    ldLen = 0;
    if (ldBuf[28] != 0x55 || ldBuf[29] != 0xCC) continue;   // bad footer: drop frame
    for (int i = 0; i < 3; i++) {
      const uint8_t *p = ldBuf + 4 + i * 8;
      uint16_t rx = p[0] | (p[1] << 8), ry = p[2] | (p[3] << 8), rv = p[4] | (p[5] << 8);
      bool empty = rx == 0 && ry == 0 && rv == 0;
      targets[i].valid = !empty;
      targets[i].x = ldDecode(rx);
      targets[i].y = ldDecode(ry);
      targets[i].v = ldDecode(rv);
    }
    targetsAt = millis();
    got = true;
  }
  return got;
}
#endif

// ------------------------------------------------------------------ MR60BHA2
#ifdef USE_MR60BHA2
static bool mrPoll() {
  if (!mr60.update(20)) return false;
  float v;
  if (mr60.getHeartRate(v)) heartRate = v;
  if (mr60.getBreathRate(v)) breathRate = v;
  if (mr60.getDistance(v)) hrDistance = v;
  humanPresent = mr60.isHumanDetected();
  vitalsAt = millis();
  return true;
}
#endif

// ------------------------------------------------------------------ output
static void sendLine(const String &line) {
  if (ETH.linkUp()) {
    udp.beginPacket(HUB_IP, HUB_PORT);
    udp.print(line);
    udp.endPacket();
  }
#ifdef USE_RS485
  digitalWrite(RS485_DE, HIGH);
  Serial2.println(line);
  Serial2.flush();
  digitalWrite(RS485_DE, LOW);
#endif
}

static void report() {
  uint32_t now = millis();
  String s;
  s.reserve(320);
  s += "{\"node\":\"" NODE_ID "\",\"seq\":";
  s += seq++;
  s += ",\"up\":";
  s += now / 1000;
  s += ",\"link\":\"";
  s += ETH.linkUp() ? "eth" : "rs485";
  s += "\"";
  if (TAMPER_PIN >= 0) {
    s += ",\"tamper\":";
    s += digitalRead(TAMPER_PIN) == HIGH ? "true" : "false";
  }
#ifdef USE_LD2450
  s += ",\"targets\":[";
  bool fresh = now - targetsAt < 1500, first = true;
  for (int i = 0; fresh && i < 3; i++) {
    if (!targets[i].valid) continue;
    if (!first) s += ",";
    first = false;
    s += "{\"x\":"; s += targets[i].x;
    s += ",\"y\":"; s += targets[i].y;
    s += ",\"v\":"; s += targets[i].v;
    s += "}";
  }
  s += "]";
#endif
#ifdef USE_MR60BHA2
  if (now - vitalsAt < 3000) {
    s += ",\"presence\":"; s += humanPresent ? "true" : "false";
    if (heartRate > 0)  { s += ",\"hr\":";   s += String(heartRate, 1); }
    if (breathRate > 0) { s += ",\"br\":";   s += String(breathRate, 1); }
    if (hrDistance > 0) { s += ",\"dist\":"; s += String(hrDistance, 2); }
  }
#endif
  s += "}";
  sendLine(s);
}

void setup() {
  Serial.begin(115200);
  if (TAMPER_PIN >= 0) pinMode(TAMPER_PIN, INPUT_PULLUP);
#ifdef USE_LD2450
  LDSerial.begin(256000, SERIAL_8N1, LD2450_RX, LD2450_TX);
#endif
#ifdef USE_MR60BHA2
  MR60Serial.begin(115200, SERIAL_8N1, MR60_RX, MR60_TX);
  mr60.begin(&MR60Serial);
#endif
#ifdef USE_RS485
  pinMode(RS485_DE, OUTPUT);
  digitalWrite(RS485_DE, LOW);
  Serial2.begin(115200, SERIAL_8N1, -1, RS485_TX);
#endif
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ETH.begin(ETH_PHY_LAN8720, ETH_ADDR, ETH_MDC, ETH_MDIO, ETH_PWR, ETH_CLK);
#else
  ETH.begin(ETH_ADDR, ETH_PWR, ETH_MDC, ETH_MDIO, ETH_PHY_LAN8720, ETH_CLK);
#endif
  udp.begin(HUB_PORT);
  Serial.println("HomeGuard node " NODE_ID " started");
}

void loop() {
  static uint32_t last = 0;
  bool changed = false;
#ifdef USE_LD2450
  changed |= ldPoll();
#endif
#ifdef USE_MR60BHA2
  changed |= mrPoll();
#endif
  uint32_t now = millis();
  // heartbeat every 1 s; radar changes at most 5x/s
  if (now - last >= 1000 || (changed && now - last >= 200)) {
    last = now;
    report();
  }
  delay(2);
}
