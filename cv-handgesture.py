import cv2
import mediapipe as mp
import serial
import time


PORT = "/dev/cu.usbmodem101"
BAUD = 9600
# ===========================

ser = serial.Serial(PORT, BAUD)
time.sleep(2)  # wait for Arduino reset

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Finger landmark indices
FINGER_TIPS = [4, 8, 12, 16, 20]   # Thumb → Pinky
FINGER_PIPS = [3, 6, 10, 14, 18]

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        finger_count = 0

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            lm = hand.landmark

            # ---- THUMB (improved x-direction check with threshold) ----
            # Compare thumb tip distance from wrist vs thumb base distance
            thumb_tip_dist = abs(lm[4].x - lm[0].x)
            thumb_base_dist = abs(lm[2].x - lm[0].x)
            if thumb_tip_dist > thumb_base_dist * 1.3:  # 30% threshold
                finger_count += 1

            # ---- OTHER FINGERS (y-direction check with threshold) ----
            for tip, pip in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
                # Finger is up only if tip is significantly higher than middle joint
                if lm[tip].y < lm[pip].y - 0.02:  # threshold
                    finger_count += 1

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        # Send number of fingers to Arduino
        ser.write(str(finger_count).encode())

        cv2.putText(
            frame,
            f"Fingers Up: {finger_count}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Hand Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
ser.close()
