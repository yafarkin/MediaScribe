"""Inspect a MediaScribe output directory before resuming a normal run."""
from hashlib import sha256
import json
from pathlib import Path


def digest(value):
    return sha256(json.dumps(value, default=str, sort_keys=True).encode()).hexdigest()


def settings_key(args):
    # Do not persist credentials. Export formats and timeouts can change between runs.
    ignored = {"api_key", "config", "file", "output_root", "skip_translation", "summarize",
               "pptx", "pdf", "obsidian", "pdf_font_file", "translation_timeout", "summary_timeout"}
    return digest({k: v for k, v in vars(args).items() if k not in ignored})


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as error:
        raise RuntimeError(f"Не удалось прочитать {path}. Выберите другую папку --output-root.") from error


def exists(path):
    return path.is_file() and path.stat().st_size > 0


def records(path, *fields):
    data = read_json(path)
    if not isinstance(data, list) or any(not isinstance(r, dict) or not all(k in r for k in fields)
                                         for r in data):
        raise RuntimeError(f"Некорректные данные в {path}. Проверьте файл или задайте --output-root.")
    return data


def read_slides(folder):
    slides = records(folder / "slides.json", "path", "time")
    for slide in slides:
        relative = Path(slide["path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("slides",):
            raise RuntimeError("Некорректный путь кадра в slides.json")
        if not exists(folder / relative):
            raise RuntimeError(f"Отсутствует кадр {relative}. Повторите с --reuse-transcript --slides.")
    return slides


def read_run(folder, fingerprint):
    if not folder.exists():
        return None
    if not folder.is_dir() or folder.is_symlink():
        raise RuntimeError(f"Выберите другую папку --output-root. Занят путь {folder}")
    raw_path = folder / "raw-transcript.json"
    if not raw_path.exists():
        allowed = {".DS_Store", "raw-transcript.json.tmp", "recognition.parts.json", "recognition.parts.json.tmp"}
        if any(p.name not in allowed for p in folder.iterdir()):
            raise RuntimeError(f"В {folder} нет подтверждённой расшифровки. Выберите другой --output-root.")
        return None
    raw = read_json(raw_path)
    if not isinstance(raw, dict) or raw.get("source") != fingerprint:
        raise RuntimeError("Кэш относится к другому или изменившемуся исходнику. Выберите другой --output-root.")
    if not isinstance(raw.get("segments"), list) or any(
            not isinstance(s, dict) or not {"start", "end", "text"} <= s.keys() for s in raw["segments"]):
        raise RuntimeError(f"Некорректные сегменты в {raw_path}")
    return raw


def validate_run(raw, args, key):
    if raw is not None and not args.reuse_transcript:
        backend = "gigaam" if raw.get("backend") == "gigaam" else "whisper"
        if backend != args.asr or raw.get("settings_key", key) != key:
            raise RuntimeError("Изменились параметры. Для нового распознавания задайте другой --output-root, "
                               "для обработки сохранённой речи добавьте --reuse-transcript.")
        if "settings_key" not in raw:
            language = (raw.get("language") or "").lower()
            target = (args.output_language or "").lower()
            if (target if target != language else "") != (raw.get("output_language") or "").lower():
                raise RuntimeError("Язык перевода изменился. Используйте --reuse-transcript.")
        print("Найдена расшифровка исходника. Проверяю оставшиеся этапы…", flush=True)
