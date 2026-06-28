import cv2
import numpy as np

# Buka kamera (simulasi feed dari drone)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    
    # Konversi ke grayscale (dasar image processing)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Deteksi tepi (edge detection) — teknik dasar computer vision
    edges = cv2.Canny(gray, 100, 200)
    
    # Tampilkan hasil
    cv2.imshow('Original', frame)
    cv2.imshow('Edge Detection', edges)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()