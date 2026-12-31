import cv2
import mediapipe as mp
import pickle
import time
from spellchecker import SpellChecker

model = pickle.load(open("model.pkl", "rb"))
spell = SpellChecker()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands()

cap = cv2.VideoCapture(0)

sentence = ""
current_word = ""
last_prediction = ""
letter_start_time = None
letter_added = False
suggestion = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            data = []
            for lm in hand_landmarks.landmark:
                data.extend([lm.x, lm.y, lm.z])

            prediction = model.predict([data])[0]

            if prediction != last_prediction:
                last_prediction = prediction
                letter_start_time = time.time()
                letter_added = False

            if not letter_added and letter_start_time and (time.time() - letter_start_time) >= 1.0:
                current_word += prediction
                letter_added = True
                suggestion = spell.correction(current_word) or ""

            elapsed = time.time() - letter_start_time if letter_start_time else 0
            progress = min(elapsed / 1.0, 1.0)
            bar_w = int(progress * 200)
            cv2.rectangle(frame, (50, 70), (50 + bar_w, 90), (0, 200, 255), -1)
            cv2.rectangle(frame, (50, 70), (250, 90), (80, 80, 80), 1)

            cv2.putText(frame, prediction, (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        2, (0, 255, 0), 3)

    else:
        last_prediction = ""
        letter_start_time = None
        letter_added = False

    h, w = frame.shape[:2]

    cv2.rectangle(frame, (0, h - 110), (w, h), (20, 20, 20), -1)

    display_current = suggestion if suggestion and suggestion.upper() != current_word.upper() else current_word
    cv2.putText(frame, f"Word: {current_word}|", (15, h - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    if suggestion and suggestion.upper() != current_word.upper():
        cv2.putText(frame, f"Suggest: {suggestion}  (TAB)", (15, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

    cv2.putText(frame, f"{sentence}", (15, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 255, 180), 2)

    cv2.imshow("Live Test", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key == 32:
        if current_word:
            sentence += current_word.upper() + " "
        current_word = ""
        suggestion = ""
    elif key == 8:
        current_word = current_word[:-1]
        suggestion = spell.correction(current_word) or "" if current_word else ""
    elif key == 9:
        if suggestion:
            current_word = suggestion
            suggestion = ""

cap.release()
cv2.destroyAllWindows()