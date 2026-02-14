import cv2
import numpy as np
import mediapipe as mp
import time

# ========== MEDIAPIPE ==========
mpHands = mp.solutions.hands
mpDraw = mp.solutions.drawing_utils

hands = mpHands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ========== CAMERA ==========
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(3, 640)
cap.set(4, 480)

canvas = None

# ========== DRAW SETTINGS ==========
colors = [(0,0,255),(255,0,0),(0,255,0),(0,0,0)]
color_index = 0
draw_color = colors[color_index]

xp, yp = 0, 0
mode = "IDLE"
last_action = 0

# ========== MAIN LOOP ==========
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    fingers = [False, False, False, False]

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0].landmark

        fingers[0] = lm[8].y < lm[6].y
        fingers[1] = lm[12].y < lm[10].y
        fingers[2] = lm[16].y < lm[14].y
        fingers[3] = lm[20].y < lm[18].y

        x = int(lm[8].x * frame.shape[1])
        y = int(lm[8].y * frame.shape[0])

        now = time.time()

        # ===== PRIORITY 1: CLEAR =====
        if not any(fingers):
            if now - last_action > 1:
                canvas = np.zeros_like(frame)
                mode = "IDLE"
                xp, yp = 0, 0
                last_action = now

        # ===== PRIORITY 2: COLOR CHANGE =====
        elif fingers[0] and fingers[1] and fingers[2]:
            if now - last_action > 1:
                color_index = (color_index + 1) % len(colors)
                draw_color = colors[color_index]
                last_action = now

        # ===== PRIORITY 3: STOP =====
        elif fingers[0] and fingers[1]:
            mode = "IDLE"
            xp, yp = 0, 0

        # ===== PRIORITY 4: DRAW =====
        elif fingers[0] and not fingers[1]:
            mode = "DRAW"

        # ===== DRAWING =====
        if mode == "DRAW":
            if xp == 0 and yp == 0:
                xp, yp = x, y

            x = int((x + xp) / 2)
            y = int((y + yp) / 2)

            cv2.line(canvas, (xp, yp), (x, y),
                     draw_color, 8, cv2.LINE_AA)
            xp, yp = x, y

        mpDraw.draw_landmarks(
            frame,
            result.multi_hand_landmarks[0],
            mpHands.HAND_CONNECTIONS
        )

    # ===== MERGE CANVAS =====
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    cv2.putText(frame, f"MODE: {mode}", (10,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("AI Powered Air Writing System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
# cd Desktop\AirDraw
# py -3.10 write.py