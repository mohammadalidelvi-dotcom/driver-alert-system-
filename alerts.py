"""alerts.py - alert escalation, simulated SIM800L GSM module, sound, event log."""
import collections, csv, os, subprocess, sys, time
import config as C

NAMES = ["OK", "LEVEL 1 - WARNING", "LEVEL 2 - DANGER", "LEVEL 3 - EMERGENCY"]


class GSMModule:
    """SIM800L emulation: emits the real AT command sequence. Set
    config.GSM_SERIAL_PORT to talk to a physical module through pyserial."""
    def __init__(self, number):
        self.number, self.count = number, 0
        self.console = collections.deque(maxlen=7)
        self.ser = None
        if C.GSM_SERIAL_PORT:
            import serial
            self.ser = serial.Serial(C.GSM_SERIAL_PORT, 9600, timeout=2)

    def _tx(self, cmd, reply="OK"):
        self.console.append(f">> {cmd[:46]}")
        if self.ser:
            self.ser.write((cmd + ("" if cmd.endswith("\x1a") else "\r\n")).encode())
            time.sleep(0.6)
            reply = self.ser.read_all().decode(errors="ignore").strip().replace("\r\n", " ")
        self.console.append(f"<< {reply[:46]}")

    def send_sms(self, text):
        self.count += 1
        self._tx("AT")
        self._tx("AT+CMGF=1")
        self._tx(f'AT+CMGS="{self.number}"', ">")
        self._tx(text + "\x1a", f"+CMGS: {self.count} OK")
        return True


class AlertManager:
    def __init__(self):
        self.gsm = GSMModule(C.ALERT_NUMBER)
        self.level, self.state_since, self.last_state = 0, time.time(), 0
        self.last_sms, self.last_beep = {}, 0.0
        self.message, self.hazard_lights, self.ignition_locked = "", False, False
        self.last_event = "-"
        if not os.path.exists(C.EVENT_LOG):
            with open(C.EVENT_LOG, "w", newline="") as f:
                csv.writer(f).writerow(["time", "level", "state", "risk", "reason", "lat", "lon"])

    def update(self, state, risk, s, driver_missing_s=0.0):
        now, reason = time.time(), ""
        if state != self.last_state:
            self.last_state, self.state_since = state, now
        held = now - self.state_since

        if s.crash:
            self.level, reason = 3, "Crash detected (%.1f g)" % s.accel
        elif state == 3:
            self.level, reason = 3, "Smoke / fire hazard"
        elif state in (1, 2):
            self.level = 1 if held < 4 else 2 if held < 10 else 3
            reason = "Drowsiness" if state == 1 else "Impaired driver"
            if self.level == 3:
                reason += " - no recovery"
        elif driver_missing_s > 4:
            self.level, reason = 2, "Driver not visible"
        else:
            self.level = 0

        self.ignition_locked = s.alcohol_hi
        self.hazard_lights = self.level == 3
        self.message = reason if self.level else ""
        if self.level >= 1:
            self._beep()
        if self.level == 3:
            self._notify(reason, risk, s)

    def _beep(self):
        gap = {1: 3.0, 2: 1.0, 3: 0.5}[self.level]
        if time.time() - self.last_beep > gap:
            self.last_beep = time.time()
            if sys.platform == "darwin":
                subprocess.Popen(["afplay", "/System/Library/Sounds/Funk.aiff"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                print("\a", end="", flush=True)

    def _notify(self, reason, risk, s):
        key = reason.split(" ")[0]
        if time.time() - self.last_sms.get(key, 0) < C.SMS_COOLDOWN:
            return
        self.last_sms[key] = time.time()
        txt = (f"ALERT: {reason} | risk {risk:.0%} | cabin {s.temp:.0f}C | "
               f"loc {s.lat:.4f},{s.lon:.4f} maps.google.com/?q={s.lat:.4f},{s.lon:.4f}")
        self.gsm.send_sms(txt)
        self.last_event = f"SMS sent: {reason}"
        with open(C.EVENT_LOG, "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%H:%M:%S"), 3, CLASSES_SAFE(self.last_state),
                                    f"{risk:.2f}", reason, s.lat, s.lon])


def CLASSES_SAFE(i):
    return ["NORMAL", "DROWSY", "IMPAIRED", "HAZARD"][i]
