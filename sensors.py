"""sensors.py - raw sensor frames -> decoded, filtered engineering units.

  DHT22 40-bit frame  -> temperature, humidity (with checksum)
  MQ-3 / MQ-2 / MQ-135 ADC counts -> voltage -> Rs -> Rs/R0 -> ppm
  EMA low-pass filter + hysteresis comparator on every channel
"""
import csv, collections, io, os, random, threading, time, urllib.request
from dataclasses import dataclass
import config as C


# ---------------------------------------------------------------- DHT22
def encode_dht22(temp_c, hum):
    h = int(round(hum * 10))
    t = int(round(abs(temp_c) * 10))
    if temp_c < 0:
        t |= 0x8000
    b = [(h >> 8) & 0xFF, h & 0xFF, (t >> 8) & 0xFF, t & 0xFF]
    b.append(sum(b) & 0xFF)
    return bytes(b).hex()


def decode_dht22(frame_hex):
    """5 bytes: HUM_H HUM_L TEMP_H TEMP_L CHECKSUM (values x10, MSB of TEMP_H = sign)."""
    b = bytes.fromhex(frame_hex.strip())
    if len(b) != 5 or (sum(b[:4]) & 0xFF) != b[4]:
        raise ValueError("DHT22 checksum/length error")
    hum = ((b[0] << 8) | b[1]) / 10.0
    temp = (((b[2] & 0x7F) << 8) | b[3]) / 10.0
    if b[2] & 0x80:
        temp = -temp
    return temp, hum


# ---------------------------------------------------------------- MQ gas sensors
def adc_to_rs(adc):
    full = (1 << C.ADC_BITS) - 1
    v = min(max(adc, 1), full - 1) / full * C.VCC          # ADC -> volts
    return C.RL * (C.VCC - v) / v                          # divider -> sensor resistance


class MQDecoder:
    def __init__(self, name):
        self.cfg = C.MQ[name]
        self.r0 = None
        self._rs = []

    @property
    def calibrated(self):
        return self.r0 is not None

    def baseline(self):
        c = self.cfg
        return c["a"] * c["clean"] ** c["b"] + c["offset"]

    def decode(self, adc):
        rs = adc_to_rs(adc)
        if self.r0 is None:                                 # warm-up: assume clean air
            self._rs.append(rs)
            if len(self._rs) >= C.CAL_SAMPLES:
                self.r0 = (sum(self._rs) / len(self._rs)) / self.cfg["clean"]
            return self.baseline()
        c = self.cfg
        return c["a"] * (rs / self.r0) ** c["b"] + c["offset"]


# ---------------------------------------------------------------- conditioning
class EMA:
    def __init__(self, alpha=0.4):
        self.alpha, self.y = alpha, None

    def __call__(self, x):
        self.y = x if self.y is None else self.alpha * x + (1 - self.alpha) * self.y
        return self.y


class Hysteresis:
    """Schmitt-trigger style: ON at >= limit, OFF below 0.8*limit (no flicker)."""
    def __init__(self, limit, ratio=0.8):
        self.on, self.off, self.state = limit, limit * ratio, False

    def __call__(self, x):
        if not self.state and x >= self.on:
            self.state = True
        elif self.state and x < self.off:
            self.state = False
        return self.state


# ---------------------------------------------------------------- raw sources
SIM_R0 = {"alcohol": 2000.0, "smoke": 5000.0, "air": 8000.0}


def _clean_ppm(name):
    c = C.MQ[name]
    return c["a"] * c["clean"] ** c["b"] + c["offset"]


def _ppm_to_adc(name, ppm):
    c = C.MQ[name]
    x = max(ppm - c["offset"], 1e-9)
    rs = SIM_R0[name] * (x / c["a"]) ** (1.0 / c["b"])
    v = C.VCC * C.RL / (rs + C.RL)
    full = (1 << C.ADC_BITS) - 1
    adc = v / C.VCC * full + random.gauss(0, 2)
    return int(min(max(adc, 0), full))


class Simulator:
    SCENARIOS = ["normal", "drunk", "fire", "stuffy", "crash"]

    def __init__(self):
        self.scenario, self.t0 = "normal", time.time()

    def set(self, name):
        self.scenario, self.t0 = name, time.time()

    def read(self):
        k = min((time.time() - self.t0) / 15.0, 1.0)         # 0 -> 1 ramp over 15 s
        s = self.scenario
        alc = _clean_ppm("alcohol") + (0.40 * k if s == "drunk" else 0)
        smk = _clean_ppm("smoke") + (600 * k * k if s == "fire" else 0)
        air = _clean_ppm("air") + (2500 * k if s == "stuffy" else 800 * k if s == "fire" else 0)
        temp = 28 + (25 * k if s == "fire" else 0) + random.gauss(0, 0.1)
        g = 6.0 if (s == "crash" and 0.1 < k < 0.2) else 1.0 + random.gauss(0, 0.03)
        return dict(
            dht_frame=encode_dht22(temp, 45 + random.gauss(0, 0.5)),
            mq3_adc=_ppm_to_adc("alcohol", alc), mq2_adc=_ppm_to_adc("smoke", smk),
            mq135_adc=_ppm_to_adc("air", air),
            seatbelt=1, accel_g=round(g, 2), lat=12.9407, lon=77.5658)  # BMSCE area


class SheetSource:
    """Last row of a published-Google-Sheet CSV (or local CSV)."""
    def __init__(self, url="", path=""):
        self.url, self.path = url, path

    def read(self):
        if self.url:
            text = urllib.request.urlopen(self.url, timeout=5).read().decode("utf-8")
        else:
            with open(self.path, newline="") as f:
                text = f.read()
        rows = list(csv.DictReader(io.StringIO(text)))
        return rows[-1]


def make_source():
    if C.SHEET_CSV_URL or C.LOCAL_CSV:
        return SheetSource(C.SHEET_CSV_URL, C.LOCAL_CSV)
    return Simulator()


# ---------------------------------------------------------------- decoded output
@dataclass
class SensorReading:
    temp: float = 28.0
    hum: float = 45.0
    alcohol: float = 0.0
    smoke: float = 0.0
    air: float = 400.0
    seatbelt: int = 1
    accel: float = 1.0
    lat: float = 0.0
    lon: float = 0.0
    temp_rate: float = 0.0           # deg C / minute
    alcohol_hi: bool = False
    smoke_hi: bool = False
    air_hi: bool = False
    temp_hi: bool = False
    crash: bool = False
    dht_ok: bool = True
    calibrated: bool = False
    valid: bool = False
    healthy: bool = True
    faults: tuple = ()


class SensorHub(threading.Thread):
    """Background thread: poll source -> decode -> filter -> publish `latest`."""
    def __init__(self, source):
        super().__init__(daemon=True)
        self.source, self.latest, self.error = source, SensorReading(), ""
        self.dec = {n: MQDecoder(n) for n in ("alcohol", "smoke", "air")}
        self.f = {n: EMA() for n in ("temp", "hum", "alcohol", "smoke", "air")}
        L = C.LIMITS
        self.hys = dict(alcohol=Hysteresis(L["alcohol"]), smoke=Hysteresis(L["smoke"]),
                        air=Hysteresis(L["air"]), temp=Hysteresis(L["temp"]))
        self.hist = collections.deque()
        self.last_th, self.dht_errors, self._run = (28.0, 45.0), 0, True
        self._prev_raw, self._same = None, 0

    def run(self):
        while self._run:
            try:
                self.latest = self._decode(self.source.read())
                self.error = ""
            except Exception as e:
                self.error = str(e)
            time.sleep(C.POLL_SECONDS)

    def stop(self):
        self._run = False

    def _decode(self, raw):
        now, dht_ok = time.time(), True
        try:
            self.last_th = decode_dht22(raw["dht_frame"])
        except Exception:
            self.dht_errors += 1
            dht_ok = False
        t, h = self.f["temp"](self.last_th[0]), self.f["hum"](self.last_th[1])
        faults, full = [], (1 << C.ADC_BITS) - 1
        if not dht_ok:
            faults.append("DHT22 checksum")

        def channel(name, key, label):                     # hold last value if the ADC is railed
            v = float(raw[key])
            if v <= 2 or v >= full - 2:
                faults.append(f"{label} ADC out of range")
                if self.f[name].y is not None:
                    return self.f[name].y
            return self.f[name](self.dec[name].decode(v))

        alc = channel("alcohol", "mq3_adc", "MQ-3")
        smk = channel("smoke", "mq2_adc", "MQ-2")
        air = channel("air", "mq135_adc", "MQ-135")
        if raw == self._prev_raw:                          # same row again and again
            self._same += 1
        else:
            self._same, self._prev_raw = 0, dict(raw)
        if self._same * C.POLL_SECONDS >= C.STALE_SECONDS:
            faults.append("stale data (not updating)")

        self.hist.append((now, t))
        while self.hist and now - self.hist[0][0] > 10:
            self.hist.popleft()
        span = now - self.hist[0][0]
        rate = (t - self.hist[0][1]) / span * 60 if span >= 3 else 0.0

        g = float(raw["accel_g"])
        return SensorReading(
            temp=t, hum=h, alcohol=alc, smoke=smk, air=air,
            seatbelt=int(float(raw["seatbelt"])), accel=g,
            lat=float(raw["lat"]), lon=float(raw["lon"]), temp_rate=rate,
            alcohol_hi=self.hys["alcohol"](alc), smoke_hi=self.hys["smoke"](smk),
            air_hi=self.hys["air"](air), temp_hi=self.hys["temp"](t),
            crash=g >= C.LIMITS["crash_g"], dht_ok=dht_ok,
            faults=tuple(faults), healthy=not faults,
            calibrated=all(d.calibrated for d in self.dec.values()), valid=True)


# ---------------------------------------------------------------- make a sample sheet
if __name__ == "__main__":
    sim, rows = Simulator(), []
    for scen in Simulator.SCENARIOS:
        sim.set(scen)
        for i in range(30):
            sim.t0 = time.time() - i * 0.5                 # fast-forward the ramp
            r = sim.read(); r["scenario"] = scen; rows.append(r)
    with open("sample_sensors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote sample_sensors.csv with", len(rows), "rows (paste into your Google Sheet)")
