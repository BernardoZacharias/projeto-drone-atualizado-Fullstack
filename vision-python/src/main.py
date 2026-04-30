import cv2
import numpy as np
import mss
import requests
import os
from datetime import datetime

API_URL = "http://localhost:3000/api/leituras"

# 🔥 pega empresa_id vindo do Node
EMPRESA_ID = os.getenv("EMPRESA_ID")

if not EMPRESA_ID:
    print("ERRO: EMPRESA_ID não foi informado pelo backend.")
    exit()

print("Empresa selecionada:", EMPRESA_ID)

detector = cv2.QRCodeDetector()
ultimo_qr = None

with mss.mss() as sct:
    monitor = sct.monitors[1]

    print("Captura iniciada. Pressione ESC para sair.")

    while True:
        screenshot = sct.grab(monitor)
        frame = np.array(screenshot)

        if frame is None or frame.size == 0:
            print("Frame inválido")
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        altura, largura, _ = frame.shape

        # 🔍 recorte central da tela
        x1 = int(largura * 0.25)
        y1 = int(altura * 0.20)
        x2 = int(largura * 0.75)
        y2 = int(altura * 0.80)

        recorte = frame[y1:y2, x1:x2]

        if recorte is None or recorte.size == 0:
            print("Recorte inválido")
            continue

        # 🔍 amplia imagem
        recorte_ampliado = cv2.resize(recorte, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(recorte_ampliado, cv2.COLOR_BGR2GRAY)

        # melhora leitura
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        data, points, _ = detector.detectAndDecode(gray)

        # fallback com threshold
        if not data:
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            data, points, _ = detector.detectAndDecode(thresh)
        else:
            thresh = gray

        # desenha área analisada
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if data:
            cv2.putText(
                frame,
                f"QR: {data[:60]}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            if data != ultimo_qr:
                ultimo_qr = data
                print("QR Code lido:", data)

                # 🔥 AGORA COM EMPRESA_ID
                payload = {
                    "empresa_id": int(EMPRESA_ID),
                    "codigo_qr": data,
                    "local_lido": "DRONE",
                    "status": "lido",
                    "timestamp": datetime.now().isoformat()
                }

                try:
                    response = requests.post(API_URL, json=payload, timeout=3)
                    print("Enviado para API:", response.status_code, response.text)
                except Exception as e:
                    print("Erro ao enviar para API:", e)

        cv2.imshow("Tela Completa", frame)
        cv2.imshow("Recorte Ampliado", recorte_ampliado)
        cv2.imshow("Processado", thresh)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cv2.destroyAllWindows()