import cv2
import mediapipe as mp
import math
import numpy as np

# --- Kalman Filter for 3D (x, y, z) ---
class KalmanFilter3D:
    def __init__(self):
        self.kalman = cv2.KalmanFilter(6, 3)  # [x,y,z,vx,vy,vz] -> [x,y,z]
        self.kalman.measurementMatrix = np.array([[1,0,0,0,0,0],
                                                  [0,1,0,0,0,0],
                                                  [0,0,1,0,0,0]], np.float32)
        self.kalman.transitionMatrix = np.array([[1,0,0,1,0,0],
                                                 [0,1,0,0,1,0],
                                                 [0,0,1,0,0,1],
                                                 [0,0,0,1,0,0],
                                                 [0,0,0,0,1,0],
                                                 [0,0,0,0,0,1]], np.float32)
        self.kalman.processNoiseCov = np.eye(6, dtype=np.float32) * 0.03

    def predict(self):
        pred = self.kalman.predict()
        return pred[:3].flatten()

    def correct(self, x, y, z):
        measurement = np.array([[np.float32(x)],
                                [np.float32(y)],
                                [np.float32(z)]])
        self.kalman.correct(measurement)

# --- Constants ---
REAL_HAND_LENGTH_CM = 18.0
FOCAL_LENGTH_PIXELS = 700
MIN_Z_CM = 20
MAX_Z_CM = 50
WRIST_ID = 0
MIDDLE_TIP_ID = 12

# --- Helper Functions ---
def euclidean_distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def map_z_to_range(z_cm):
    return max(min(z_cm, MAX_Z_CM), MIN_Z_CM)

def convert_pixel_to_cm(x_pixel, y_pixel, ref_px_dist):
    pixels_per_cm = ref_px_dist / REAL_HAND_LENGTH_CM
    x_cm = round(x_pixel / pixels_per_cm, 2)
    y_cm = round(y_pixel / pixels_per_cm, 2)
    return x_cm, y_cm

def estimate_z_cm(real_hand_length_cm, focal_length_px, pixel_length_px):
    if pixel_length_px == 0:
        return MAX_Z_CM
    z = (real_hand_length_cm * focal_length_px) / pixel_length_px
    return map_z_to_range(round(z, 2))

# --- MediaPipe Initialization ---
cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

kf = KalmanFilter3D()

# --- Main Loop ---
while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lm_points = []
            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_points.append((cx, cy))

            if len(lm_points) > MIDDLE_TIP_ID:
                wrist = lm_points[WRIST_ID]
                middle_tip = lm_points[MIDDLE_TIP_ID]
                pixel_dist = euclidean_distance(wrist, middle_tip)

                x_cm, y_cm = convert_pixel_to_cm(wrist[1], wrist[0], pixel_dist)
                z_cm = estimate_z_cm(REAL_HAND_LENGTH_CM, FOCAL_LENGTH_PIXELS, pixel_dist)

                # Kalman Filter prediction and correction
                predicted = kf.predict()
                kf.correct(x_cm, y_cm, z_cm)

                # Draw current and predicted values
                cv2.putText(img, f"Actual: X={x_cm} Y={y_cm} Z={z_cm}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(img, f"Pred: X={predicted[0]:.1f} Y={predicted[1]:.1f} Z={predicted[2]:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Hand Tracking with Kalman Filter", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()