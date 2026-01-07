import os
import zipfile
import shutil
import subprocess
from pathlib import Path

import torch
import soundfile as sf
import numpy as np

# =========================
# УСТАНОВКА ЗАВИСИМОСТЕЙ
# =========================

def install_dependencies():
    pkgs = ["yadisk", "demucs", "soundfile"]
    for pkg in pkgs:
        subprocess.run(["pip", "install", "-q", pkg])

install_dependencies()

import yadisk
from demucs.apply import apply_model
from demucs import pretrained

# =========================
# ОСНОВНАЯ ФУНКЦИЯ
# =========================

def separate_audio_and_upload(
    yandex_disk_zip_path: str,
    extract_to: str,
    output_dir: str,
    yandex_token: str,
    upload_dir: str = "/LLM_PostPunk"
):
    """
    Загружает zip с Яндекс.Диска, извлекает .flac,
    разделяет на вокал и инструментал,
    упаковывает результат и загружает обратно.
    """

    extract_to = Path(extract_to)
    output_dir = Path(output_dir)

    extract_to.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # =========================
    # ЗАГРУЗКА С ЯНДЕКС.ДИСКА
    # =========================

    ydisk = yadisk.YaDisk(token=yandex_token)

    local_zip = "/content/input.zip"  # ❗ строка, не Path

    print("⬇️ Загружаю архив с Яндекс.Диска...")

    if os.path.exists(local_zip):
        os.remove(local_zip)

    ydisk.download(yandex_disk_zip_path, local_zip)

    # =========================
    # РАСПАКОВКА
    # =========================

    print("📦 Распаковываю архив...")
    with zipfile.ZipFile(local_zip, "r") as zip_ref:
        zip_ref.extractall(extract_to)

    # =========================
    # ПОИСК FLAC
    # =========================

    flac_files = list(extract_to.rglob("*.flac"))
    if not flac_files:
        raise RuntimeError("❌ FLAC файлы не найдены")

    print(f"🎵 Найдено FLAC файлов: {len(flac_files)}")

    # =========================
    # ЗАГРУЗКА МОДЕЛИ
    # =========================

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"⚙️ Используем устройство: {device}")

    model = pretrained.get_model("htdemucs")
    model.to(device).eval()

    # =========================
    # ФУНКЦИЯ РАЗДЕЛЕНИЯ
    # =========================

    def separate(audio_path: Path):
        wav, sr = sf.read(audio_path)
        wav = torch.from_numpy(wav.T).float()

        if sr != 44100:
            wav = torch.nn.functional.interpolate(
                wav.unsqueeze(0),
                size=int(wav.shape[-1] * 44100 / sr),
                mode="linear",
                align_corners=False,
            ).squeeze(0)
            sr = 44100

        wav = wav.to(device)

        with torch.no_grad():
            sources = apply_model(
                model,
                wav[None],
                device=device,
                split=True,
                overlap=0.25,
            )[0]

        drums, bass, other, vocals = sources
        instrumental = drums + bass + other

        return (
            vocals.cpu().numpy().T,
            instrumental.cpu().numpy().T,
            sr,
        )

    # =========================
    # ОБРАБОТКА ФАЙЛОВ
    # =========================

    for flac in flac_files:
        print(f"🎧 Обрабатываю: {flac.name}")

        song_dir = output_dir / flac.stem
        song_dir.mkdir(exist_ok=True)

        shutil.copy(flac, song_dir / flac.name)

        vocals, instrumental, sr = separate(flac)

        sf.write(song_dir / "vocals.wav", vocals, sr)
        sf.write(song_dir / "instrumental.wav", instrumental, sr)

    # =========================
    # АРХИВАЦИЯ
    # =========================

    zip_out = Path(f"{output_dir.name}.zip")
    print("📦 Архивирую результат...")

    with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zipf:
        for file in output_dir.rglob("*"):
            zipf.write(file, file.relative_to(output_dir))

    # =========================
    # ЗАГРУЗКА ОБРАТНО
    # =========================

    # =========================
    # ЗАГРУЗКА НА ЯНДЕКС.ДИСК
    # =========================

    zip_out = f"{output_dir}.zip"          # строка
    upload_path = f"{upload_dir}/{os.path.basename(zip_out)}"

    print("⬆️ Загружаю результат на Яндекс.Диск...")
    ydisk.upload(zip_out, upload_path, overwrite=True)

    print(f"✅ Готово! Загружено в {upload_path}")

    # =========================
    # ЧИСТКА
    # =========================

    if os.path.exists(local_zip):
        os.remove(local_zip)

    if os.path.exists(zip_out):
        os.remove(zip_out)

