import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from ultralytics import YOLO

from model import CNN

# ── Configuração ──
MODELO_CNN       = "recognize-cat-model.pth"
NOMES            = {0: "Nininha", 1: "Diego", 2: "Bolota"}
CORES            = {0: (255, 180, 0), 1: (0, 200, 255), 2: (100, 255, 100)}
CONFIANCA_MINIMA = 0.5

transform = transforms.Compose([
    transforms.Resize((120, 120)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# ── Carrega modelos ──
print("Carregando modelos...")
detector     = YOLO("yolov8n.pt")   # baixa automatico na 1a vez (~6MB)
classificador = CNN()
classificador.load_state_dict(torch.load(MODELO_CNN, map_location="cpu"))
classificador.eval()
print("Pronto! Pressione Q para sair.")

# ── Camera ──
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erro: camera nao encontrada.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # 1. YOLO detecta gatos — classes=[15] = cat no dataset COCO
    resultados = detector(frame, classes=[15], verbose=False, conf=0.4)
    boxes = resultados[0].boxes

    if len(boxes) == 0:
        cv2.rectangle(frame, (0, 0), (w, 50), (20, 20, 20), -1)
        cv2.putText(frame, "Nenhum gato detectado", (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 120, 120), 2, cv2.LINE_AA)
    else:
        # 2. Para cada gato detectado, classifica qual e
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            recorte = frame[y1:y2, x1:x2]
            if recorte.size == 0:
                continue

            # Converte recorte BGR -> RGB -> PIL -> tensor
            img_pil = Image.fromarray(cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB))
            tensor  = transform(img_pil).unsqueeze(0)

            with torch.no_grad():
                saida     = classificador(tensor)
                probs     = torch.softmax(saida, dim=1)[0]
                classe    = probs.argmax().item()
                confianca = probs[classe].item()

            cor  = CORES[classe]
            nome = NOMES[classe] if confianca >= CONFIANCA_MINIMA else "?"

            # Retangulo ao redor do gato
            cv2.rectangle(frame, (x1, y1), (x2, y2), cor, 2)

            # Label acima do box
            label   = f"{nome}  {confianca:.0%}"
            lw, lh  = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0]
            lx      = x1
            ly      = max(y1 - 10, lh + 10)
            cv2.rectangle(frame, (lx, ly - lh - 8), (lx + lw + 10, ly + 4), cor, -1)
            cv2.putText(frame, label, (lx + 5, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)

            # Barras de confianca dentro do box
            bar_y = y2 - 80
            if bar_y > y1 + 10:
                bar_max = min(120, x2 - x1 - 12)
                for i, (idx, n) in enumerate(NOMES.items()):
                    prob_val = probs[idx].item()
                    bx = x1 + 6
                    by = bar_y + i * 24
                    bw = int(prob_val * bar_max)
                    c  = CORES[idx] if idx == classe else (60, 60, 60)
                    cv2.rectangle(frame, (bx, by), (bx + bar_max, by + 14), (30, 30, 30), -1)
                    cv2.rectangle(frame, (bx, by), (bx + bw,      by + 14), c,            -1)
                    cv2.putText(frame, f"{n[0]}: {prob_val:.0%}",
                                (bx + bar_max + 4, by + 11),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.putText(frame, "Q = sair", (w - 100, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)

    cv2.imshow("Recognize Cats", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()