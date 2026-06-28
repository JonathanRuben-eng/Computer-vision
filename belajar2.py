import cv2
import numpy as np

cap = cv2.VideoCapture(0)

print("=== COLOR TRACKER ===")
print("Arahkan kamera ke benda MERAH atau HIJAU")
print("Tekan 'q' untuk keluar")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Konversi BGR → HSV (lebih stabil untuk deteksi warna)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # ── Definisi range warna MERAH ──
    merah_bawah1 = np.array([0, 120, 70])
    merah_atas1  = np.array([10, 255, 255])
    merah_bawah2 = np.array([170, 120, 70])
    merah_atas2  = np.array([180, 255, 255])

    # ── Definisi range warna HIJAU ──
    hijau_bawah = np.array([40, 70, 70])
    hijau_atas  = np.array([80, 255, 255])

    # Buat mask (filter) untuk setiap warna
    mask_merah = cv2.add(
        cv2.inRange(hsv, merah_bawah1, merah_atas1),
        cv2.inRange(hsv, merah_bawah2, merah_atas2)
    )
    mask_hijau = cv2.inRange(hsv, hijau_bawah, hijau_atas)

    # Hilangkan noise kecil dengan morphology
    kernel = np.ones((5, 5), np.uint8)
    mask_merah = cv2.morphologyEx(mask_merah, cv2.MORPH_OPEN, kernel)
    mask_hijau = cv2.morphologyEx(mask_hijau, cv2.MORPH_OPEN, kernel)

    # ── Proses deteksi MERAH ──
    contours_m, _ = cv2.findContours(mask_merah, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours_m:
        area = cv2.contourArea(cnt)
        if area > 1000:  # filter objek kecil
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w // 2, y + h // 2
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(frame, f'MERAH ({cx},{cy})', (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # ── Proses deteksi HIJAU ──
    contours_h, _ = cv2.findContours(mask_hijau, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours_h:
        area = cv2.contourArea(cnt)
        if area > 1000:
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w // 2, y + h // 2
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
            cv2.putText(frame, f'HIJAU ({cx},{cy})', (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Tampilkan semua window
    cv2.imshow('Camera Feed', frame)
    cv2.imshow('Mask Merah', mask_merah)
    cv2.imshow('Mask Hijau', mask_hijau)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()