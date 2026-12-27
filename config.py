"""config.py - every tunable number in one place."""

# ---------------- sensor input ----------------
SHEET_CSV_URL = ""      # paste Google Sheet "Publish to web -> CSV" link here
LOCAL_CSV = ""          # or a local csv path (e.g. "sample_sensors.csv")
# If both are empty, the built-in simulator is used (keys 1-5 switch scenario)
POLL_SECONDS = 1.0
STALE_SECONDS = 30.0    # warn if the sheet row has not changed for this long

# ---------------- ADC / MQ sensor model ----------------
ADC_BITS = 10           # Arduino-style 10-bit ADC (use 12 for ESP32)
VCC = 5.0
RL = 10_000.0           # load resistor on the MQ module (ohm)
CAL_SAMPLES = 10        # first N samples are assumed clean air -> gives R0

# ppm = a * (Rs/R0)^b + offset ; "clean" = Rs/R0 in clean air (datasheet).
# Constants are curve fits commonly used for these sensors: calibrate for real use.
MQ = {
    "alcohol": dict(a=0.3934, b=-1.504, clean=60.0, offset=0.0),     # MQ-3, mg/L
    "smoke":   dict(a=3616.1, b=-2.675, clean=9.83, offset=0.0),     # MQ-2, ppm
    "air":     dict(a=110.47, b=-2.862, clean=3.6,  offset=400.0),   # MQ-135, CO2 ppm
}

# ---------------- thresholds ----------------
LIMITS = dict(
    alcohol=0.15,       # mg/L breath (approx. 0.03% BAC)
    smoke=100.0,        # ppm (MQ-2 smoke curve)
    air=1500.0,         # CO2-equivalent ppm
    temp=45.0,          # deg C cabin
    temp_rate=5.0,      # deg C per minute (fire / heat build-up)
    crash_g=4.0,        # g
)

# ---------------- vision ----------------
CAL_SECONDS = 4.0       # look at the camera, eyes open, at start
CLOSED_RATIO = 0.70     # eye is "closed" when EAR < 0.70 * personal baseline
PERCLOS_WINDOW = 30.0   # seconds
YAWN_MAR = 0.60

# ---------------- alerts / GSM ----------------
ALERT_NUMBER = "+91XXXXXXXXXX"
GSM_SERIAL_PORT = None  # e.g. "/dev/tty.usbserial-0001" for a real SIM800L; None = simulated
SMS_COOLDOWN = 60.0     # seconds between SMS of the same type
EVENT_LOG = "events.csv"
