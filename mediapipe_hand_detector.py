import cv2
import mediapipe as mp
import time

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def bbox_from_landmarks(landmarks, image_width, image_height, pad=10):
    xs = [lm.x for lm in landmarks.landmark]
    ys = [lm.y for lm in landmarks.landmark]
    x_min = int(min(xs) * image_width) - pad
    x_max = int(max(xs) * image_width) + pad
    y_min = int(min(ys) * image_height) - pad
    y_max = int(max(ys) * image_height) + pad
    # clamp
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(image_width - 1, x_max)
    y_max = min(image_height - 1, y_max)
    return x_min, y_min, x_max, y_max

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Couldn't open camera. Close other apps that may be using it.")
        return

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:
        prev_time = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            h, w = frame.shape[:2]

            # Convert BGR->RGB for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            # Convert back to BGR for OpenCV display
            out_frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            if results.multi_hand_landmarks:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    # bounding box from landmarks
                    x1, y1, x2, y2 = bbox_from_landmarks(hand_landmarks, w, h, pad=10)
                    label = handedness.classification[0].label  # "Left" or "Right"
                    score = handedness.classification[0].score
                    # draw bbox and label
                    cv2.rectangle(out_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(out_frame, f"{label} {score:.2f}", (x1, max(15, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    # optionally draw landmarks
                    mp_drawing.draw_landmarks(out_frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # FPS counter
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if prev_time else 0.0
            prev_time = curr_time
            cv2.putText(out_frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow("Hand Detector (MediaPipe)", out_frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()