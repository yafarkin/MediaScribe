"""Interactive project setup shared by setup.sh and setup.bat."""
import argparse
from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

from transcribe import ROOT, model_files, configure_media_path


def confirm(question):
    return input(f"{question} [y/N] ").strip().lower() in {"y", "yes", "д", "да"}


def missing_packages(files):
    from pip._vendor.packaging.requirements import Requirement

    for filename in files:
        for line in (ROOT / filename).read_text().splitlines():
            if not line or line.startswith(("#", "-r ")):
                continue
            req = Requirement(line)
            if req.marker and not req.marker.evaluate():
                continue
            try:
                if metadata.version(req.name) in req.specifier:
                    continue
            except metadata.PackageNotFoundError:
                pass
            print(f"Нужен пакет {line}")
            yield req.name


def check_media(interactive, python):
    configure_media_path()
    missing = []
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name) or subprocess.run(
                [name, "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            missing.append(name)
    if not missing:
        print("FFmpeg и ffprobe найдены.")
        return True
    print("Не найдены", ", ".join(missing))
    if interactive and confirm("Скачать ffmpeg и ffprobe в .runtime/ffmpeg проекта?"):
        subprocess.run([str(python), "-m", "pip", "install", "--only-binary=:all:", "--no-deps",
                        "--target", ".runtime/ffmpeg", "--upgrade", "ffmpeg-binaries-compat==1.1.0"], check=True)
        return check_media(False, python)
    print("Установите FFmpeg или повторите настройку. https://ffmpeg.org/download.html")
    return False


def model_ready(name):
    folder, files = model_files(name)
    missing = [f for f in files if not (folder / f).is_file() or not (folder / f).stat().st_size]
    print(name, "не хватает " + ", ".join(missing) if missing else "файлы на месте", flush=True)
    return not missing


def setup(asr, speakers, interactive):
    engines = ["whisper", "gigaam"] if asr == "both" else [asr]
    env = Path(".venv")
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    print(f"Проверка {asr} ({env})", flush=True)
    missing = [name for name in engines if not model_ready(name)]
    voices = not speakers or model_ready("speakers")
    if not python.is_file():
        print(f"Нет окружения {env}")
        if not interactive or not confirm(f"Создать {env}?"):
            return False
        create = [sys.executable, "-m", "venv", str(env)]
        if subprocess.run(create).returncode:
            package = f"python{sys.version_info.major}.{sys.version_info.minor}-venv"
            if not shutil.which("apt-get") or not confirm(f"Установить {package} через apt?"):
                return False
            subprocess.run(["sudo", "apt-get", "install", package], check=True)
            subprocess.run(create, check=True)
    files = ["requirements.txt"]
    if "gigaam" in engines:
        files.append("requirements-gigaam.txt")
    if speakers:
        files.append("requirements-speakers.txt")
    probe = [str(python), "bootstrap.py", "--probe", *files]
    if subprocess.run(probe).returncode:
        if not interactive or not confirm(f"Установить зависимости в {env}?"):
            return False
        subprocess.run([str(python), "-m", "ensurepip", "--upgrade"], check=True)
        subprocess.run([str(python), "-m", "pip", "install",
                        *[arg for f in files for arg in ("-r", f)]], check=True)
        subprocess.run(probe, check=True)
    if subprocess.run([str(python), "-m", "pip", "check"]).returncode:
        print(f"Конфликт зависимостей в {env}. Проверьте сообщения pip check.")
        return False
    print("Зависимости установлены.", flush=True)
    media = check_media(interactive, python)
    ready = True
    for name in missing:
        if interactive and confirm(f"Скачать модель {name}?"):
            subprocess.run([str(python), "prepare.py", "--asr", name], check=True)
            ready = model_ready(name) and ready
        else:
            ready = False
    if not voices and interactive:
        print("Для pyannote нужны принятые условия на Hugging Face и HF_TOKEN.")
        if os.getenv("HF_TOKEN") and confirm("Скачать модель голосов?"):
            subprocess.run([str(python), "prepare.py", "--speakers-only"], check=True)
            voices = model_ready("speakers")
    if ready and voices and media:
        for name in engines:
            print(f'Запуск: {python} transcribe.py "запись.mp3" --asr {name}' + (" --speakers" if speakers else ""))
    return ready and voices and media


def main():
    os.chdir(ROOT)
    if sys.argv[1:2] == ["--probe"]:
        if sys.version_info[:2] not in {(3, 11), (3, 12)}:
            sys.exit("В окружении нужен Python 3.11 или 3.12.")
        try:
            return int(bool(list(missing_packages(sys.argv[2:]))))
        except ModuleNotFoundError:
            sys.exit("В окружении отсутствует pip.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Только проверка без изменений")
    parser.add_argument("--asr", choices=["whisper", "gigaam", "both"])
    parser.add_argument("--speakers", action="store_true")
    args = parser.parse_args()
    print("Python", sys.version.split()[0])
    interactive = not args.check
    choice = args.asr or "whisper"
    if interactive and not args.asr:
        choice = {"": "whisper", "1": "whisper", "2": "gigaam", "3": "both"}.get(
            input("Распознавание: 1 Whisper, 2 GigaAM, 3 обе модели [1] ").strip())
        if not choice:
            parser.error("Выберите 1, 2 или 3")
    speakers = args.speakers or (interactive and confirm("Нужно разделение голосов через pyannote?"))
    ok = setup(choice, speakers, interactive)
    print("Всё готово." if ok else "Настройка не завершена. Запустите установщик повторно.")
    return int(not ok)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError, EOFError, KeyboardInterrupt) as error:
        sys.exit(f"Настройка прервана. {error}")
