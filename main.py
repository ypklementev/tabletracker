import cv2
import pandas as pd
import argparse
import numpy as np
from ultralytics import YOLO

# -----------------------------
# Globals for polygon selection
# -----------------------------
points = []

def click_event(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))

# -----------------------------
# Utils
# -----------------------------

def point_in_polygon(point, polygon):
    return cv2.pointPolygonTest(np.array(polygon), point, False) >= 0

# -----------------------------
# Main
# -----------------------------

def run(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error opening video")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ---- Video writer ----
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter("output.mp4", fourcc, fps, (width, height))
    if not out.isOpened():
        print("VideoWriter failed, trying XVID...")
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        out = cv2.VideoWriter("output.avi", fourcc, fps, (width, height))

    ret, frame = cap.read()
    if not ret:
        print("Empty video")
        return

    # Select polygon ROI
    cv2.imshow("Select ROI (4+ points, press q)", frame)
    cv2.setMouseCallback("Select ROI (4+ points, press q)", click_event)

    while True:
        temp = frame.copy()
        for p in points:
            cv2.circle(temp, p, 5, (0,255,0), -1)
        if len(points) > 1:
            cv2.polylines(temp, [np.array(points)], False, (0,255,0), 2)

        cv2.imshow("Select ROI (4+ points, press q)", temp)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    polygon = points.copy()

    # YOLO model
    model = YOLO("yolov8n.pt")

    state = "empty"
    state_buffer = []
    buffer_size = 10  # anti-flicker

    events = []
    last_empty_time = None
    last_delay = None

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]

        person_in_roi = False

        for box in results.boxes:
            cls = int(box.cls[0])
            if cls != 0:  # person only
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            if point_in_polygon((cx, cy), polygon):
                person_in_roi = True
                cv2.rectangle(frame, (x1,y1),(x2,y2),(255,0,0),2)

        # ----------- STATE MACHINE -----------
        state_buffer.append(person_in_roi)
        if len(state_buffer) > buffer_size:
            state_buffer.pop(0)

        stable_presence = sum(state_buffer) > buffer_size // 2
        timestamp = frame_id / fps

        if state == "empty" and stable_presence:
            state = "approach"
            events.append({"event":"approach","time":timestamp})

        elif state == "approach" and stable_presence:
            state = "occupied"
            events.append({"event":"occupied","time":timestamp})

            if last_empty_time is not None:
                delay = timestamp - last_empty_time
                last_delay = delay
                events.append({"event":"delay","value":delay})

        elif state == "occupied" and not stable_presence:
            state = "empty"
            last_empty_time = timestamp
            events.append({"event":"empty","time":timestamp})

        # ----------- DRAW -----------
        color = {
            "empty": (0,255,0),
            "approach": (0,255,255),
            "occupied": (0,0,255)
        }[state]

        # ROI polygon
        if len(polygon) > 1:
            cv2.polylines(frame, [np.array(polygon)], True, color, 2)

        # overlays
        h, w = frame.shape[:2]

        def put_text_right(frame, text, y, scale, color):
            (text_w, text_h), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2
            )
            x = w - text_w - 20

            cv2.putText(
                frame,
                text,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                2
            )

        # все строки справа снизу
        put_text_right(frame, f"State: {state}", h - 80, 1, color)
        put_text_right(frame, f"Time: {timestamp:.2f}s", h - 50, 0.8, (255,255,255))

        if last_delay is not None:
            put_text_right(frame, f"Last delay: {last_delay:.2f}s", h - 20, 0.8, (0,200,255))

        # write + show
        out.write(frame)
        cv2.imshow("Frame", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

        frame_id += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # ----------- ANALYTICS -----------
    df = pd.DataFrame(events)
    delays = df[df.event == "delay"].values if len(df) else []

    if len(delays) > 0:
        print("Average delay:", delays.mean())
        print("Median delay:", delays.median())
        print("Count:", len(delays))
        df.to_csv("events.csv", index=False)
    else:
        print("No delays detected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    args = parser.parse_args()

    run(args.video)