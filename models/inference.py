import numpy as np
import cv2

CHARSET = '0123456789+-*/=()'
BLANK = 0
CTC_HEIGHT, CTC_WIDTH = 32, 256


def normalize_text(text):
    # simbol versi lain disamakan ke CHARSET: x -> *, : -> /; karakter lain dibuang
    text = text.translate(str.maketrans({"x": "*", "X": "*", "×": "*", ":": "/", "÷": "/", "−": "-", "–": "-"}))
    return "".join(char for char in text if char in CHARSET)


def clean_line(gray):
    # tinta gelap di kertas terang -> tinta hitam di kertas putih, cahaya rata
    kernel = max(3, gray.shape[0] // 6) | 1
    paper = cv2.dilate(gray, np.ones((kernel, kernel), np.uint8)).astype(np.float32)
    ink = 1 - gray.astype(np.float32) / np.maximum(paper, 1)
    ink = np.clip(ink - np.median(ink), 0, None)
    ink = np.clip(ink / max(np.percentile(ink, 99.5), 0.05), 0, 1)
    return (255 * (1 - ink)).astype(np.uint8)


def to_ctc_input(clean, margin=8):
    # tinta selalu mulai 8 px dari kiri (data train 3-9 px). Crop yang mepet ke tinta membuat CTC
    # kehilangan karakter pertama: di val, CRNN-CTC turun dari EM 0.95 ke 0.43 pada margin 0 px.
    width = min(CTC_WIDTH, max(1, round(clean.shape[1] * CTC_HEIGHT / clean.shape[0])))
    line = cv2.resize(255 - clean, (width, CTC_HEIGHT), interpolation=cv2.INTER_AREA)
    ink_columns = np.flatnonzero(line.max(0) > 0)
    line = line[:, ink_columns[0]:CTC_WIDTH - margin + ink_columns[0]] if len(ink_columns) else line[:, :0]
    canvas = np.zeros((CTC_HEIGHT, CTC_WIDTH), np.uint8)
    canvas[:, margin:margin + line.shape[1]] = line
    return canvas


def ink_frames(images, frames):
    # jumlah irisan yang boleh dibaca CTC: sampai tinta terakhir + 2, padding hitam di kanan dibuang.
    # Tanpa batas ini CNN-CTC bisa belajar menaruh karakter terakhir di irisan paling kanan tanpa melihat tintanya.
    has_ink = images.reshape(len(images), -1, images.shape[-1]).max(1) > 0     # (B, lebar)
    ends = images.shape[-1] - has_ink[:, ::-1].argmax(1)
    return np.minimum(-(-ends // (images.shape[-1] // frames)) + 2, frames)


def greedy_decode(log_probs, lengths):
    # log_probs numpy (T, B, kelas), lengths = irisan valid per baris -> [(teks, confidence)] sebanyak B
    probs = np.exp(log_probs)
    best, peaks = probs.argmax(-1), probs.max(-1)
    results = []
    for column, length in enumerate(lengths):
        chars, confidences, previous = [], [], BLANK
        for step, klass in enumerate(best[:length, column]):
            if klass != BLANK and klass != previous:
                chars.append(CHARSET[klass - 1])
                confidences.append(peaks[step, column])
            elif klass != BLANK:
                confidences[-1] = max(confidences[-1], peaks[step, column])
            previous = klass
        results.append(("".join(chars), float(min(confidences)) if confidences else 0.0))
    return results
