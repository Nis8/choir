"""
Air Choir - ungli upar/neeche karo, ek soft "aaah" choir jaisi awaaz baje.
Gaate waqt sur (pitch) pakadne me madad ke liye. Koi instrument nahi.

Install:
    pip install --upgrade mediapipe opencv-python numpy sounddevice

Run:
    python air_choir.py
    python air_choir.py --root C --scale major
    python air_choir.py --scale minor --root A
    python air_choir.py --camera 1

Use:
  * Ungli seedhi (upar) = us ungli ka note bajta rahega.  Ungli mod di (neeche) = note dheere band.
  * Baaye haath ki ungliyan = neeche ke sur, daaye haath ki ungliyan = upar ke sur
    (baaye pinky sabse low  ->  daaye pinky sabse high, piano ki tarah).
  * Kai ungliyan ek saath upar = chord / harmony.
  * Keys:  -  /  =   octave neeche / upar
           S         scale badlo (major, minor, pentatonic, chromatic ...)
           R         root note badlo (C, C#, D ...)
           D         debug on/off      ESC = band
"""
import argparse
import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------- config
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
HAND_CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
             (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
             (18, 19), (19, 20), (0, 17)]
TIPS = [4, 8, 12, 16, 20]          # thumb, index, middle, ring, pinky
PIPS = [None, 6, 10, 14, 18]

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "pentatonic": [0, 2, 4, 7, 9],
    "minor-pent": [0, 3, 5, 7, 10],
    "chromatic": list(range(12)),
}
SCALE_ORDER = list(SCALES)
BASE_MIDI = 48                      # C3

# ungli "seedhi" maanne ki seema (tip-wrist / pip-wrist). Zarurat ho to badliye.
EXT_ON, EXT_OFF = 1.20, 1.05
THUMB_ON, THUMB_OFF = 0.70, 0.50    # thumb: tip se index-knuckle ki doori / hatheli

SR = 44100
K = 14                              # harmonics per voice
DETUNE_CENTS = (-9.0, 0.0, 9.0)     # choir jaisa chorus effect
ATTACK_TAU, RELEASE_TAU = 0.12, 0.30


def midi_to_freq(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def midi_to_name(m):
    return f"{NAMES[m % 12]}{m // 12 - 1}"


# ---------------------------------------------------------------- choir voice
class Voice:
    def __init__(self):
        n = K * len(DETUNE_CENTS)
        self.freqs = np.full(n, 100.0)
        self.amps = np.zeros(n)
        self.ph = np.random.rand(n) * 2 * np.pi
        self.g = 0.0
        self.target = 0.0
        self.midi = None

    def set_note(self, midi):
        if midi == self.midi:
            return
        f = midi_to_freq(midi)
        mult, amps, freqs = np.arange(1, K + 1), [], []
        for c in DETUNE_CENTS:
            fr = f * mult * 2 ** (c / 1200)
            hz = f * mult
            # "aaah" jaisi awaaz: 800 Hz aur 1150 Hz ke aaspaas harmonics ubhaare
            formant = 1 + 2.2 * np.exp(-((hz - 800) / 260) ** 2) + 1.6 * np.exp(-((hz - 1150) / 320) ** 2)
            a = formant / mult
            a[hz > 5500] = 0.0
            freqs.append(fr)
            amps.append(a)
        amps = np.concatenate(amps)
        amps /= amps.sum() + 1e-9
        self.amps = amps
        self.freqs = np.concatenate(freqs)
        self.midi = midi


VOICES = [Voice() for _ in range(10)]
_clock = [0.0]


def audio_cb(outdata, frames, time_info, status):
    t = _clock[0] + np.arange(frames) / SR
    _clock[0] += frames / SR
    vib = 1 + 0.0035 * np.sin(2 * np.pi * 5.3 * t)           # halka vibrato
    out = np.zeros(frames)
    for v in VOICES:
        if v.target == 0.0 and v.g < 1e-3:
            v.g = 0.0
            continue
        tau = ATTACK_TAU if v.target > v.g else RELEASE_TAU
        g1 = v.g + (v.target - v.g) * (1 - math.exp(-frames / (SR * tau)))
        env = np.linspace(v.g, g1, frames)
        v.g = g1
        inc = (v.freqs[:, None] * vib[None, :]) * (2 * np.pi / SR)
        ph = v.ph[:, None] + np.cumsum(inc, axis=1)
        v.ph = ph[:, -1] % (2 * np.pi)
        out += (v.amps[:, None] * np.sin(ph)).sum(0) * env
    outdata[:, 0] = np.tanh(out * 0.35).astype(np.float32)


# ---------------------------------------------------------------- hand logic
def finger_ext(P, fi, was):
    palm = math.dist(P[0], P[9]) or 1.0
    if fi == 0:
        r = math.dist(P[4], P[5]) / palm
        on, off = THUMB_ON, THUMB_OFF
    else:
        r = math.dist(P[0], P[TIPS[fi]]) / (math.dist(P[0], P[PIPS[fi]]) or 1.0)
        on, off = EXT_ON, EXT_OFF
    if was:
        return r > off, r
    return r > on, r


def slot_of(side, fi):
    # baaya haath: pinky(4)->slot0 ... thumb(0)->slot4 ; daaya: thumb->slot5 ... pinky->slot9
    return (4 - fi) if side == "L" else (5 + fi)


def slot_midi(slot, root, octave, scale):
    steps = SCALES[scale]
    n = len(steps)
    return BASE_MIDI + root + 12 * octave + steps[slot % n] + 12 * (slot // n)


# ---------------------------------------------------------------- drawing
AMBER = (102, 209, 255)


def txt(frame, s, pos, scale=0.7, col=(255, 255, 255), th=2):
    cv2.putText(frame, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(frame, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def draw_bar(frame, active, root, octave, scale):
    h, w = frame.shape[:2]
    bw, gap = int(w * 0.07), 8
    total = 10 * bw + 9 * gap
    x0, y0, y1 = (w - total) // 2, int(h * 0.85), int(h * 0.97)
    ov = frame.copy()
    for i in range(10):
        x = x0 + i * (bw + gap)
        if active[i]:
            cv2.rectangle(ov, (x, y0), (x + bw, y1), AMBER, -1)
        else:
            cv2.rectangle(ov, (x, y0), (x + bw, y1), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.5, frame, 0.5, 0, frame)
    for i in range(10):
        x = x0 + i * (bw + gap)
        cv2.rectangle(frame, (x, y0), (x + bw, y1), AMBER if active[i] else (230, 230, 230), 2 if active[i] else 1)
        name = midi_to_name(slot_midi(i, root, octave, scale))
        (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        txt(frame, name, (x + (bw - tw) // 2, (y0 + y1) // 2 + 8))
    txt(frame, f"{NAMES[root % 12]} {scale}   octave {octave:+d}", (x0, y0 - 12), 0.6)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--root", default="C", help="C, C#, D ... B")
    ap.add_argument("--scale", default="major", choices=SCALE_ORDER)
    args = ap.parse_args()

    root = NAMES.index(args.root.upper().replace("♯", "#"))
    scale, octave = args.scale, 0

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit("Camera nahi khula. --camera 1 try kijiye.")

    if not os.path.exists(MODEL):
        print("Hand model download ho raha hai...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6))
    last_ts = 0

    def retune():
        for i, v in enumerate(VOICES):
            v.set_note(slot_midi(i, root, octave, scale))

    retune()
    stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32",
                             callback=audio_cb, latency="low")
    stream.start()

    win = "Air Choir"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    state = {}                       # (side, finger) -> bool
    debug = True

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.time()

        ts = max(int(now * 1000), last_ts + 1)
        last_ts = ts
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), ts)

        hands = []
        for i, lm in enumerate(res.hand_landmarks or []):
            P = [(p.x * w, p.y * h) for p in lm]
            label = res.handedness[i][0].category_name if res.handedness else "Right"
            hands.append((P, "L" if label == "Left" else "R"))
        if len(hands) == 2:                          # screen ke baaye wala = L, daaye wala = R
            hands.sort(key=lambda e: e[0][0][0])
            hands = [(hands[0][0], "L"), (hands[1][0], "R")]

        active = [False] * 10
        seen = set()
        dbg = []
        for P, side in hands:
            seen.add(side)
            for a, b in HAND_CONN:
                cv2.line(frame, (int(P[a][0]), int(P[a][1])), (int(P[b][0]), int(P[b][1])), (255, 255, 255), 1, cv2.LINE_AA)
            rs = []
            for fi in range(5):
                ext, r = finger_ext(P, fi, state.get((side, fi), False))
                state[(side, fi)] = ext
                rs.append(f"{r:.2f}")
                slot = slot_of(side, fi)
                active[slot] = ext
                tx, ty = int(P[TIPS[fi]][0]), int(P[TIPS[fi]][1])
                if ext:
                    cv2.circle(frame, (tx, ty), 16, AMBER, -1, cv2.LINE_AA)
                    txt(frame, midi_to_name(slot_midi(slot, root, octave, scale)), (tx - 18, ty - 24), 0.7, AMBER)
                else:
                    cv2.circle(frame, (tx, ty), 8, (200, 200, 200), 2, cv2.LINE_AA)
            dbg.append(f"{side}: " + " ".join(rs))
        for side in ("L", "R"):                      # haath gaya to us ke note band
            if side not in seen:
                for fi in range(5):
                    state[(side, fi)] = False

        for i, v in enumerate(VOICES):
            v.target = 1.0 if active[i] else 0.0

        draw_bar(frame, active, root, octave, scale)
        if not hands:
            txt(frame, "Haath dikhaiye. Ungli upar = note, neeche = band", (30, 50), 0.9)
        if debug:
            txt(frame, "   ".join(dbg) or "no hands", (20, h - 8), 0.5)

        cv2.imshow(win, frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            break
        elif k in (ord("d"), ord("D")):
            debug = not debug
        elif k == ord("="):
            octave = min(octave + 1, 2)
            retune()
        elif k == ord("-"):
            octave = max(octave - 1, -2)
            retune()
        elif k in (ord("s"), ord("S")):
            scale = SCALE_ORDER[(SCALE_ORDER.index(scale) + 1) % len(SCALE_ORDER)]
            retune()
        elif k in (ord("r"), ord("R")):
            root = (root + 1) % 12
            retune()

    stream.stop()
    stream.close()
    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()