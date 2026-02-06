import cv2
import mediapipe as mp
import pygame

pygame.mixer.init()
pygame.mixer.music.load(
    "/Users/argenkulzhanov/Desktop/Computer vision/first_vision/music/dancing.mp3"
)

music_started = False
music_paused = True

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

def fingers_up(hand_landmarks):
    tips = [8, 12, 16, 20]
    fingers = []

    for tip in tips:
        fingers.append(
            hand_landmarks.landmark[tip].y <
            hand_landmarks.landmark[tip - 2].y
        )

    return fingers

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmarks, handedness in zip(
            result.multi_hand_landmarks,
            result.multi_handedness
        ):
            label = handedness.classification[0].label


            if label != "Right":
                continue

            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            fingers = fingers_up(hand_landmarks)
            fingers_sum = sum(fingers)

            if fingers_sum == 0 and music_paused:
                if not music_started:
                    pygame.mixer.music.play(-1)
                    music_started = True
                else:
                    pygame.mixer.music.unpause()

                music_paused = False
                print("PLAY / UNPAUSE")

            elif fingers_sum == 4 and not music_paused:
                pygame.mixer.music.pause()
                music_paused = True
                print("PAUSE")

    cv2.imshow("Hand Gesture Music Control", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
