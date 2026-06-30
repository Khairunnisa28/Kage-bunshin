import cv2
import mediapipe as mp
import numpy as np
import time

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

mp_selfie = mp.solutions.selfie_segmentation
segment = mp_selfie.SelfieSegmentation(model_selection=1)

cap = cv2.VideoCapture(0)

clone_mode = False
clone_time = 0


def distance(p1,p2):
    return ((p1.x-p2.x)**2 + (p1.y-p2.y)**2)**0.5


def detect_naruto_sign(hand_landmarks):

    if len(hand_landmarks) != 2:
        return False

    h1 = hand_landmarks[0]
    h2 = hand_landmarks[1]

    index1 = h1.landmark[8]
    index2 = h2.landmark[8]

    pip1 = h1.landmark[6]
    pip2 = h2.landmark[6]

    up1 = index1.y < pip1.y
    up2 = index2.y < pip2.y

    close = distance(index1,index2) < 0.08

    return up1 and up2 and close


def shift(img,x,y):

    h,w = img.shape[:2]
    M = np.float32([[1,0,x],[0,1,y]])
    return cv2.warpAffine(img,M,(w,h))


def smoke_effect(frame):

    for i in range(8):

        x = np.random.randint(200,450)
        y = np.random.randint(200,400)

        cv2.circle(
            frame,
            (x,y),
            np.random.randint(20,50),
            (200,200,200),
            -1
        )


while True:

    ret, frame = cap.read()
    frame = cv2.flip(frame,1)

    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    seg = segment.process(rgb)

    mask = seg.segmentation_mask > 0.5
    mask = mask.astype(np.uint8)*255

    person = cv2.bitwise_and(frame,frame,mask=mask)

    output = frame.copy()

    if result.multi_hand_landmarks:

        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(output,hand,mp_hands.HAND_CONNECTIONS)

        if detect_naruto_sign(result.multi_hand_landmarks) and not clone_mode:

            clone_mode = True
            clone_time = time.time()


    if clone_mode:

        elapsed = time.time() - clone_time

        # asap ninja
        if elapsed < 0.6:
            smoke_effect(output)

        # clone kiri
        if elapsed > 0.6:
            clone_left = shift(person,-220,0)
            output = np.where(clone_left>0,clone_left,output)

        # clone kanan
        if elapsed > 1.2:
            clone_right = shift(person,220,0)
            output = np.where(clone_right>0,clone_right,output)


    output = np.where(person>0,person,output)

    cv2.imshow("Naruto Shadow Clone",output)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()