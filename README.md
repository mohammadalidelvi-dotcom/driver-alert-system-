# Smart Driver Drowsiness & Cabin Safety System

Live camera + cabin sensors -> features -> from-scratch neural network (GRU) + safety rules -> alerts.

## Files
| File | Role |
|---|---|
| `main.py` | Live system: webcam, sensors, AI decision, on-screen display |
| `vision.py` | MediaPipe landmarks -> EAR, MAR, PERCLOS, blinks, yawns, head pose, sway, gaze + input-quality gate |
| `sensors.py` | DHT22 frame decode, MQ-3/MQ-2/MQ-135 ADC->ppm, filters, hysteresis, fault detection, simulator, Google-Sheet/CSV reader |
| `nn.py` | Neural-network library written from scratch (Dense, Conv1D, GRU, Adam, early stopping, gradient check) |
| `ml.py` | Temporal brain (GRU) with online fine-tuning + rule engine + fusion |
| `alerts.py` | Level 1-3 escalation, sound, simulated SIM800L SMS, event log |
| `config.py` | All thresholds and settings |
| `data.py` | Features, split without leakage, windows, synthetic generator, CSV export (`python data.py`) |
| `collect_data.py` | Record your labelled sessions from the webcam |
| `extract_from_videos.py` | Turn real labelled videos into training data |
| `train.py` | Train MLP / CNN / GRU, compare with rules, ablation, figures -> `results/` |
| `metrics.py` | Accuracy, confusion matrix, precision/recall/F1, ROC-AUC (from scratch) |
| `models/` | Trained weights (`best.npz` is what main.py loads) |
| `data/` | `synthetic_{sessions,train,val,test}.csv` (SIMULATED - pipeline test only) |

## Workflow
1. `pip install opencv-python mediapipe numpy matplotlib`
2. `python nn.py` - gradient check (put the numbers in the report)
3. Get REAL data (use at least one):
   - `python collect_data.py` - 10+ sessions of 3-5 min, vary lighting / glasses / people
   - `python extract_from_videos.py videos --out data/real_sessions.csv` with folders `videos/normal`, `videos/drowsy`, `videos/impaired`
4. `python train.py --data data/real_sessions.csv`
5. `python main.py`

## Data quality rules built in
- Frames are ignored when lighting is too dark/bright, the face is too small, the head is turned away, or calibration happened with eyes shut.
- Sensors: DHT22 checksum, railed-ADC detection (holds last value), stale-data warning; faults shown on screen and nothing is recorded while a fault is active.
- Train/val/test split is by session (or chronological with a gap) so windows never leak between sets.

## Honest limits
- Data in `data/synthetic_*.csv` is simulated: use it only to test the pipeline, never as report results.
- Camera "impaired" detection is a behavioural proxy; the alcohol reading is simulated here (MQ-3 on real hardware is only approximate).
- MediaPipe (landmarks) and OpenCV (camera) are existing packages; everything from features onwards is written in this project.
