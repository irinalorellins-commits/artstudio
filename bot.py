import asyncio
import base64
import html
import io
import json
import logging
import os
import re
import uuid
import zipfile
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np
from openai import AsyncOpenAI
from telegram import (
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaDocument,
    InputMediaPhoto,
    MenuButtonCommands,
    ReplyKeyboardRemove,
    Update,
)
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# =========================
# КОНФИГУРАЦИЯ И ПЕРЕМЕННЫЕ
# =========================
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("photostudio_bot")

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
ROUTMY_API_KEY = os.getenv("ROUTMY_API_KEY", "").strip()
ALLOWED_USER_ID_RAW = os.getenv("ALLOWED_USER_ID", "").strip()
ROUTMY_BASE_URL = os.getenv("ROUTMY_BASE_URL", "https://api.rout.my/v1").rstrip("/")

DATA_DIR = Path(os.getenv("DATA_DIR", ".")).resolve()
REFS_DIR = DATA_DIR / "refs"
STATE_FILE = DATA_DIR / "bot_state.json"

MAX_REFS = 10
ALBUM_WAIT_SEC = 2.0
HTTP_TIMEOUT = 180.0
TELEGRAM_DOWNLOAD_LIMIT_BYTES = 20 * 1024 * 1024

ALLOWED_IDS = {
    int(x.strip())
    for x in re.split(r"[,\s;]+", ALLOWED_USER_ID_RAW)
    if x.strip().isdigit()
}

# Текстовые модели (primary -> fallback)
WRITER_MODELS = {
    "gemini": {
        "label": "Gemini",
        "primary": "google/gemini-4-neon",
        "fallback": "google/gemini-4-carbon",
    },
    "gpt": {
        "label": "GPT",
        "primary": "openai/gpt-6.3-astra",
        "fallback": "openai/gpt-6.2-astra",
    },
}

# Фото-модели (primary -> optional fallback)
IMAGE_MODELS = {
    "nb21": {
        "label": "NB 2.1",
        "primary": "google/nano-banana-2.1",
        "fallback": None,
    },
    "nb3": {
        "label": "NB 3",
        "primary": "google/nano-banana-3",
        "fallback": None,
    },
    "nbpro": {
        "label": "NB Pro",
        "primary": "google/gemini-3-pro-image",
        "fallback": None,
    },
    "gpt26": {
        "label": "GPT 2.6",
        "primary": "openai/gpt-image-2.6-sunburst",
        "fallback": "openai/gpt-image-2.5-sunburst",
    },
}

# Форматы: точный размер -> мягкий fallback размер + словесное описание
ASPECT_RATIOS = {
    "9:16": {"exact": "1024x1792", "fallback": "1024x1536", "desc": "9:16 vertical aspect ratio"},
    "3:4":  {"exact": "1152x1536", "fallback": "1024x1536", "desc": "3:4 vertical portrait aspect ratio"},
    "2:3":  {"exact": "1024x1536", "fallback": "1024x1536", "desc": "2:3 vertical aspect ratio"},
    "1:1":  {"exact": "1024x1024", "fallback": "1024x1024", "desc": "1:1 square aspect ratio"},
    "4:3":  {"exact": "1536x1152", "fallback": "1536x1024", "desc": "4:3 horizontal aspect ratio"},
    "16:9": {"exact": "1792x1024", "fallback": "1536x1024", "desc": "16:9 widescreen horizontal aspect ratio"},
}

TARGET_ENGINES = {
    "nb": "NanoBanana",
    "gpt": "GPT Image",
}


# =========================
# КЛИЕНТ OPENAI (ROUT.MY)
# =========================
openai_client: Optional[AsyncOpenAI] = None


def get_openai_client() -> AsyncOpenAI:
    global openai_client
    if openai_client is None:
        openai_client = AsyncOpenAI(
            api_key=ROUTMY_API_KEY,
            base_url=ROUTMY_BASE_URL,
            max_retries=0,
            timeout=HTTP_TIMEOUT,
        )
    return openai_client


# =========================
# ХРАНИЛИЩЕ СОСТОЯНИЯ И КЭШ
# =========================
STATE_LOCK = asyncio.Lock()

DEFAULT_STATE: Dict[str, Any] = {
    "mode": "gen",             # "gen" | "prompt"
    "image_model": "nb3",      # "nb21" | "nb3" | "nbpro" | "gpt26"
    "aspect_ratio": "9:16",    # key in ASPECT_RATIOS
    "count": 2,                # 1 | 2
    "auto_png": False,         # bool
    "writer": "gemini",        # "gemini" | "gpt"
    "target_engine": "nb",     # "nb" | "gpt"
    "prompt_lang": "en",       # "en" | "ru"
    "refs": {},                # ref_id -> {"name": str, "file": str}
    "selected_refs": [],       # list[ref_id]
}

STATE: Dict[str, Any] = {}

# Временные кэши в RAM (строго до 5 записей для экономии памяти на Bothost)
TEMP_REFS: List[bytes] = []
BATCH_CACHE: OrderedDict[str, List[bytes]] = OrderedDict()
GEN_CACHE: OrderedDict[str, Dict[str, Any]] = OrderedDict()
PROMPT_CACHE: OrderedDict[str, Dict[str, Any]] = OrderedDict()
PROMPT_MSG_MAP: OrderedDict[int, str] = OrderedDict()  # telegram message_id -> pid
LAST_PROMPT_ID: Optional[str] = None
ALBUM_BUFFER: Dict[str, Dict[str, Any]] = {}


def cache_put(cache: OrderedDict, key: Any, value: Any, max_items: int = 5) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_items:
        cache.popitem(last=False)


def load_state() -> None:
    global STATE
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    loaded = {}
    if STATE_FILE.exists():
        try:
            loaded = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read bot_state.json: %s", exc)

    STATE = {**DEFAULT_STATE, **loaded}
    if STATE["image_model"] not in IMAGE_MODELS:
        STATE["image_model"] = DEFAULT_STATE["image_model"]
    if STATE["aspect_ratio"] not in ASPECT_RATIOS:
        STATE["aspect_ratio"] = DEFAULT_STATE["aspect_ratio"]
    if STATE["writer"] not in WRITER_MODELS:
        STATE["writer"] = DEFAULT_STATE["writer"]
    if STATE["target_engine"] not in TARGET_ENGINES:
        STATE["target_engine"] = DEFAULT_STATE["target_engine"]
    if STATE["prompt_lang"] not in ("en", "ru"):
        STATE["prompt_lang"] = "en"
    if STATE["count"] not in (1, 2):
        STATE["count"] = 2

    valid_refs = {}
    for rid, info in dict(STATE.get("refs", {})).items():
        fpath = REFS_DIR / info.get("file", "")
        if fpath.is_file():
            valid_refs[rid] = info
    STATE["refs"] = valid_refs
    STATE["selected_refs"] = [rid for rid in STATE.get("selected_refs", []) if rid in valid_refs]


async def save_state() -> None:
    async with STATE_LOCK:
        REFS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(STATE, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(STATE_FILE)


# =========================
# УТИЛИТЫ: ОШИБКИ, ТЕКСТ, ФОТО
# =========================
def short_err(exc: Any, limit: int = 350) -> str:
    """Очистка HTML, извлечение сути ошибки и обрезка до 350 символов."""
    raw = ""
    if isinstance(exc, Exception):
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            err_obj = body.get("error")
            if isinstance(err_obj, dict) and err_obj.get("message"):
                raw = str(err_obj["message"])
            elif body.get("message"):
                raw = str(body["message"])
        if not raw:
            raw = str(exc)
    elif isinstance(exc, dict):
        err_obj = exc.get("error")
        if isinstance(err_obj, dict) and err_obj.get("message"):
            raw = str(err_obj["message"])
        elif exc.get("message"):
            raw = str(exc["message"])
        else:
            raw = str(exc)
    else:
        raw = str(exc)

    cleaned = re.sub(r"<[^>]+>", " ", raw)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 1].rstrip() + "…"
    return cleaned or "Неизвестная ошибка API"


def is_ref_limit_error(err_text: str) -> bool:
    low = err_text.lower()
    patterns = [
        "too many image",
        "maximum number of image",
        "max image",
        "at most",
        "exceeds the maximum",
        "image limit",
        "слишком много изображ",
    ]
    return any(p in low for p in patterns)


def clean_prompt_text(text: str) -> str:
    """Очищает готовый промпт от обёрток markdown, префиксов и Midjourney-флагов."""
    t = text.strip()
    fence = re.match(r"^```[a-zA-Z0-9_-]*\s*\n(.*?)\n```$", t, flags=re.DOTALL)
    if fence:
        t = fence.group(1).strip()
    else:
        t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    t = re.sub(r"\s*--(?:ar|v|style|stylize|chaos|no|q|s|seed)\s+\S+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^(?:Prompt|Промпт)\s*:\s*", "", t, flags=re.IGNORECASE)
    return t.strip()


def looks_like_pasted_prompt(text: str) -> bool:
    """Определяет, вставил ли пользователь целый готовый промпт (вместе с просьбой отредактировать)."""
    low = text.lower()
    markers = (
        "preserve the exact appearance",
        "сохрани точную внешность",
        "subject & pose:",
        "attire & footwear:",
        "environment, lighting & camera:",
        "framing & pose geometry",
    )
    if any(m in low for m in markers):
        return True
    return len(text) >= 450


def detect_mime(img_bytes: bytes) -> str:
    if img_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if img_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if img_bytes[:4] == b"RIFF" and img_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def to_png_bytes(img_bytes: bytes) -> bytes:
    """Гарантирует честный PNG без сжатия. Если уже PNG — возвращает байты 1-в-1."""
    if img_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return img_bytes
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return img_bytes
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else img_bytes


def compress_character_ref_jpeg(img_bytes: bytes, max_side: int = 1536, quality: int = 90) -> bytes:
    """Сжимает референс персонажа в JPEG (max_side=1536, quality=90), чтобы /backup укладывался в 20 МБ."""
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return img_bytes

    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        white = np.full_like(bgr, 255.0)
        img = (bgr * alpha + white * (1.0 - alpha)).astype(np.uint8)
    elif img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    h, w = img.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else img_bytes


def prepare_ref_bytes(img_bytes: bytes, max_side: int = 2048) -> Tuple[bytes, str, str]:
    """Подготавливает разовый референс: если слишком огромный (>2048px или >4.5MB), аккуратно сжимает."""
    mime = detect_mime(img_bytes)
    ext = "png" if mime == "image/png" else "jpg"
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return img_bytes, mime, ext

    h, w = img.shape[:2]
    if max(h, w) <= max_side and len(img_bytes) <= 4_500_000 and mime in ("image/jpeg", "image/png"):
        return img_bytes, mime, ext

    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    if ok:
        return buf.tobytes(), "image/jpeg", "jpg"
    return img_bytes, mime, ext


def bytes_to_data_uri(img_bytes: bytes) -> str:
    data, mime, _ = prepare_ref_bytes(img_bytes, max_side=1600)
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def decode_data_uri(uri: str) -> Optional[bytes]:
    match = re.search(r"data:image/[a-zA-Z0-9.+-]+;base64,([A-Za-z0-9+/=\s]+)", uri)
    if not match:
        return None
    b64_clean = re.sub(r"\s+", "", match.group(1))
    return base64.b64decode(b64_clean)


async def extract_image_bytes(payload: Any) -> bytes:
    """
    Универсальная распаковка картинки из ответа rout.my:
    - data[0].url с data:image/...;base64,...
    - data[0].b64_json
    - data[0].url с обычной http/https ссылкой
    - ответы /chat/completions (message.images, content list, markdown data-uri/url)
    """
    if hasattr(payload, "model_dump"):
        obj = payload.model_dump()
    elif isinstance(payload, dict):
        obj = payload
    else:
        obj = {"raw": str(payload)}

    candidate_url: Optional[str] = None
    candidate_b64: Optional[str] = None

    data_list = obj.get("data")
    if isinstance(data_list, list) and data_list:
        first = data_list[0]
        if isinstance(first, dict):
            if first.get("b64_json"):
                candidate_b64 = first["b64_json"]
            elif first.get("url"):
                candidate_url = first["url"]
            elif first.get("image"):
                val = first["image"]
                if isinstance(val, str):
                    if val.startswith("data:image") or val.startswith("http"):
                        candidate_url = val
                    else:
                        candidate_b64 = val

    if not candidate_b64 and not candidate_url and isinstance(obj.get("choices"), list) and obj["choices"]:
        msg = obj["choices"][0].get("message", {}) or {}
        images_field = msg.get("images")
        if isinstance(images_field, list) and images_field:
            im0 = images_field[0]
            if isinstance(im0, str):
                candidate_url = im0
            elif isinstance(im0, dict):
                iu = im0.get("image_url")
                if isinstance(iu, dict) and iu.get("url"):
                    candidate_url = iu["url"]
                elif isinstance(iu, str):
                    candidate_url = iu
                elif im0.get("url"):
                    candidate_url = im0["url"]
                elif im0.get("b64_json"):
                    candidate_b64 = im0["b64_json"]

        content = msg.get("content")
        if not candidate_b64 and not candidate_url:
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "image_url":
                        iu = part.get("image_url")
                        if isinstance(iu, dict) and iu.get("url"):
                            candidate_url = iu["url"]
                            break
                        elif isinstance(iu, str):
                            candidate_url = iu
                            break
                    elif part.get("type") == "image" and part.get("data"):
                        candidate_b64 = part["data"]
                        break
                    elif part.get("type") == "text" and isinstance(part.get("text"), str):
                        if "data:image/" in part["text"]:
                            candidate_url = part["text"]
                            break
            elif isinstance(content, str):
                if "data:image/" in content:
                    candidate_url = content
                else:
                    m_url = re.search(r"https?://[^\s\)\"']+", content)
                    if m_url:
                        candidate_url = m_url.group(0)

    if candidate_b64:
        if candidate_b64.startswith("data:image"):
            decoded = decode_data_uri(candidate_b64)
            if decoded:
                return decoded
        return base64.b64decode(re.sub(r"\s+", "", candidate_b64))

    if candidate_url:
        if "data:image/" in candidate_url:
            decoded = decode_data_uri(candidate_url)
            if decoded:
                return decoded
        if candidate_url.startswith("http://") or candidate_url.startswith("https://"):
            async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=True) as hc:
                r = await hc.get(candidate_url)
                r.raise_for_status()
                return r.content

    raise ValueError("API вернул ответ без изображения (проверь баланс или статус модели на rout.my).")


# =========================
# РАБОТА С ПЕРСОНАЖАМИ
# =========================
def get_selected_ref_items() -> List[Tuple[str, bytes]]:
    items: List[Tuple[str, bytes]] = []
    for rid in STATE.get("selected_refs", []):
        info = STATE.get("refs", {}).get(rid)
        if not info:
            continue
        fpath = REFS_DIR / info["file"]
        if fpath.is_file():
            items.append((info["name"], fpath.read_bytes()))
    return items


def find_ref_by_name(name: str) -> Optional[str]:
    target = name.strip().lower()
    for rid, info in STATE.get("refs", {}).items():
        if info["name"].strip().lower() == target:
            return rid
    return None


def build_prompt_with_refs(
    base_prompt: str,
    named_refs: List[Tuple[str, bytes]],
    extra_refs: List[bytes],
    ratio_key: str,
    append_ratio_text: bool = False,
) -> Tuple[str, List[bytes]]:
    """Собирает итоговый промпт с нумерованной привязкой персонажей + список всех байтов фото (до MAX_REFS)."""
    all_images: List[bytes] = []
    prefix_parts: List[str] = []

    idx = 1
    for char_name, img_bytes in named_refs:
        if len(all_images) >= MAX_REFS:
            break
        all_images.append(img_bytes)
        prefix_parts.append(f"Reference image {idx} = {char_name}.")
        idx += 1

    for img_bytes in extra_refs:
        if len(all_images) >= MAX_REFS:
            break
        all_images.append(img_bytes)

    prompt = clean_prompt_text(base_prompt)
    if prefix_parts:
        prompt = " ".join(prefix_parts) + "\n\n" + prompt

    if append_ratio_text:
        ratio_desc = ASPECT_RATIOS[ratio_key]["desc"]
        if ratio_key not in prompt:
            prompt = f"{prompt}\n\nAspect ratio: {ratio_desc}."

    return prompt, all_images


# =========================
# ГЕНЕРАЦИЯ И РЕДАКТИРОВАНИЕ ФОТО
# =========================
async def _call_chat_image_endpoint(
    model_id: str,
    prompt: str,
    ref_images: List[bytes],
    ratio_key: str,
) -> bytes:
    """Резервный вызов генерации/редактирования через /v1/chat/completions."""
    client = get_openai_client()
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img in ref_images:
        content.append({"type": "image_url", "image_url": {"url": bytes_to_data_uri(img)}})

    attempts = [
        {"modalities": ["image", "text"], "aspect_ratio": ratio_key},
        {"aspect_ratio": ratio_key},
        {},
    ]
    last_exc: Optional[Exception] = None
    for extra in attempts:
        try:
            kwargs: Dict[str, Any] = {
                "model": model_id,
                "messages": [{"role": "user", "content": content}],
            }
            if extra:
                kwargs["extra_body"] = extra
            resp = await client.chat.completions.create(**kwargs)
            return await extract_image_bytes(resp)
        except Exception as exc:
            last_exc = exc
            status = getattr(exc, "status_code", None)
            if status in (400, 422):
                continue
            raise
    raise last_exc or RuntimeError("Не удалось получить изображение через chat/completions")


async def _call_images_edit_http(
    model_id: str,
    prompt: str,
    ref_images: List[bytes],
    size: Optional[str],
    aspect_ratio: Optional[str],
    field_name: str,
) -> Tuple[int, Any]:
    """Прямой multipart-запрос на /v1/images/edits с поддержкой до 10 референсов."""
    files = []
    for i, raw in enumerate(ref_images):
        data, mime, ext = prepare_ref_bytes(raw)
        files.append((field_name, (f"ref_{i + 1}.{ext}", data, mime)))

    form_data: Dict[str, str] = {
        "model": model_id,
        "prompt": prompt,
        "n": "1",
    }
    if size:
        form_data["size"] = size
    if aspect_ratio:
        form_data["aspect_ratio"] = aspect_ratio

    headers = {"Authorization": f"Bearer {ROUTMY_API_KEY}"}
    url = f"{ROUTMY_BASE_URL}/images/edits"

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as hc:
        resp = await hc.post(url, headers=headers, data=form_data, files=files)
        try:
            body = resp.json()
        except Exception:
            body = resp.text
        return resp.status_code, body


async def generate_one_image_for_model(
    model_id: str,
    base_prompt: str,
    named_refs: List[Tuple[str, bytes]],
    extra_refs: List[bytes],
    ratio_key: str,
) -> bytes:
    """
    Генерирует 1 кадр с каскадом сохранения честной пропорции:
    1) exact_size + aspect_ratio
    2) при 400/422 -> aspect_ratio БЕЗ size (чтобы не потерять 9:16 и т.п.)
    3) при 400/422 -> fallback_size + пропорция текстом в промпте
    4) при 404/405/501 или отказе /images/* -> /chat/completions
    """
    ratio_cfg = ASPECT_RATIOS[ratio_key]
    exact_size = ratio_cfg["exact"]
    fallback_size = ratio_cfg["fallback"]

    prompt_exact, all_refs = build_prompt_with_refs(
        base_prompt, named_refs, extra_refs, ratio_key, append_ratio_text=False
    )
    prompt_fallback, _ = build_prompt_with_refs(
        base_prompt, named_refs, extra_refs, ratio_key, append_ratio_text=True
    )

    client = get_openai_client()

    # СЛУЧАЙ 1: Генерация с нуля (без референсов)
    if not all_refs:
        gen_attempts = [
            {"prompt": prompt_exact, "size": exact_size, "extra_body": {"aspect_ratio": ratio_key}},
            {"prompt": prompt_exact, "extra_body": {"aspect_ratio": ratio_key}},
            {"prompt": prompt_fallback, "size": fallback_size},
        ]
        last_exc: Optional[Exception] = None
        for idx, params in enumerate(gen_attempts):
            try:
                resp = await client.images.generate(model=model_id, n=1, **params)
                return await extract_image_bytes(resp)
            except Exception as exc:
                last_exc = exc
                status = getattr(exc, "status_code", None)
                if status in (400, 422):
                    if idx < len(gen_attempts) - 1:
                        continue
                    try:
                        return await _call_chat_image_endpoint(model_id, prompt_fallback, [], ratio_key)
                    except Exception:
                        raise exc
                if status in (404, 405, 501):
                    return await _call_chat_image_endpoint(model_id, prompt_exact, [], ratio_key)
                raise
        raise last_exc or RuntimeError("Не удалось сгенерировать изображение")

    # СЛУЧАЙ 2: Редактирование / генерация с 1..10 референсами
    primary_field = "image[]" if len(all_refs) > 1 else "image"
    alt_field = "image" if primary_field == "image[]" else "image[]"

    edit_attempts: List[Tuple[str, Optional[str], Optional[str], str]] = [
        (prompt_exact, exact_size, ratio_key, primary_field),
        (prompt_exact, None, ratio_key, primary_field),
        (prompt_fallback, fallback_size, None, primary_field),
    ]
    if len(all_refs) > 1:
        edit_attempts.extend([
            (prompt_exact, None, ratio_key, alt_field),
            (prompt_fallback, fallback_size, None, alt_field),
        ])

    last_status = 0
    last_err_txt = ""
    for prm, sz, ar, fld in edit_attempts:
        status, body = await _call_images_edit_http(model_id, prm, all_refs, sz, ar, fld)
        if 200 <= status < 300:
            return await extract_image_bytes(body)

        last_status = status
        last_err_txt = short_err(body)

        if is_ref_limit_error(last_err_txt):
            raise ValueError(f"Ограничение rout.my по количеству референсов ({len(all_refs)} фото): {last_err_txt}")

        if status in (404, 405, 501):
            return await _call_chat_image_endpoint(model_id, prompt_exact, all_refs, ratio_key)

        if status in (400, 422):
            continue

        raise RuntimeError(f"HTTP {status}: {last_err_txt}")

    try:
        return await _call_chat_image_endpoint(model_id, prompt_fallback, all_refs, ratio_key)
    except Exception:
        raise RuntimeError(f"HTTP {last_status}: {last_err_txt}")


async def generate_one_image_with_fallback(
    model_key: str,
    base_prompt: str,
    named_refs: List[Tuple[str, bytes]],
    extra_refs: List[bytes],
    ratio_key: str,
) -> Tuple[bytes, str]:
    """Запускает выбранную фото-модель и при сбое (если задан fallback) пробует резервную."""
    cfg = IMAGE_MODELS[model_key]
    primary = cfg["primary"]
    fallback = cfg.get("fallback")
    try:
        img = await generate_one_image_for_model(primary, base_prompt, named_refs, extra_refs, ratio_key)
        return img, cfg["label"]
    except ValueError:
        raise
    except Exception as exc:
        if not fallback:
            raise
        logger.warning("Primary image model %s failed (%s), trying fallback %s", primary, short_err(exc), fallback)
        img = await generate_one_image_for_model(fallback, base_prompt, named_refs, extra_refs, ratio_key)
        return img, f"{cfg['label']} (резерв)"


# =========================
# РЕЖИМ B: ГЕНЕРАТОР И РЕДАКТОР ПРОМПТОВ
# =========================
def build_prompt_writer_system_instruction(target_engine: str, lang: str, ratio_key: str) -> str:
    ratio_desc = ASPECT_RATIOS[ratio_key]["desc"]

    if lang == "ru":
        lang_rules = (
            "Write the entire final prompt strictly in natural, vivid RUSSIAN.\n"
            "Exact opening sentence by number of people in the photo:\n"
            "- 1 person: «Сохрани точную внешность человека с референс-изображения.»\n"
            "- 2 people: «Сохрани точную внешность обоих людей с референс-изображений.»\n"
            "- 3+ people: «Сохрани точную внешность всех людей с референс-изображений.»\n"
            "Exact tattoo rule to include in the opening paragraph: "
            "«Сохрани только те татуировки, которые видны на загруженном референсе, — остальную кожу оставь чистой, не добавляя новых татуировок.»\n"
            "Never describe facial features, eye color, hair color, or skin tone of the model in the example — always link to the reference "
            "(e.g. «соответствуя естественному цвету волос и тону кожи с референс-изображения»). "
            "For men, explicitly preserve their exact natural haircut/hairstyle shape from the reference image.\n"
            "Strictly preserve real body build and proportions from the reference without exaggerating curves or idealizing anatomy "
            "(«строго сохраняя естественное, реальное телосложение и пропорции с референс-изображения без преувеличения форм и идеализации анатомии»). "
            "NEVER use words like «пышные формы», «песочные часы», «фигуристая», curvy, voluptuous, hourglass."
        )
    else:
        lang_rules = (
            "Write the entire final prompt strictly in natural, high-end editorial ENGLISH.\n"
            "Exact opening sentence by number of people in the photo:\n"
            "- 1 person: \"Preserve the exact appearance from the reference image.\"\n"
            "- 2 people: \"Preserve the exact appearance of both people from the reference images.\"\n"
            "- 3+ people: \"Preserve the exact appearance of all people from the reference images.\"\n"
            "Exact tattoo rule to include in the opening paragraph: "
            "\"Keep only the exact visible tattoos from the uploaded reference image—keep all other skin clean without adding new tattoos.\" "
            "(Use plural \"uploaded reference images\" for 2+ people.)\n"
            "NEVER describe facial features, eye color, hair color, or skin tone of the example model — always link to natural traits from the reference "
            "(e.g. \"matching their natural hair color and skin tone from the reference image\"). "
            "For men, explicitly instruct to keep their exact natural haircut shape and hair texture from their reference image.\n"
            "Strictly preserve real body build and proportions: explicitly write \"strictly maintaining exact natural, realistic body build and proportions "
            "from the reference image without exaggerating curves or idealizing anatomy\" (adapted for plural if 2+ people). "
            "FORBIDDEN words: curvy, voluptuous, hourglass."
        )

    if target_engine == "nb":
        engine_rules = (
            "TARGET ENGINE: NanoBanana (Gemini Image / NanoBanana 2.1 / 3 / Pro).\n"
            "Style: vivid, cinematic, grounded high-fashion/editorial prose cleanly organized into logical blocks (WITHOUT numbered template headers):\n"
            "1) Opening paragraph: exact appearance-preservation sentence + cinematic genre/mood + target format "
            f"({ratio_desc}) + brief scene overview + exact tattoo rule.\n"
            "2) Subject & Pose: (* bullet lines) exact framing/crop, natural body build preservation, posture, limbs, hands, head angle, gaze, expression (for couples/groups, describe each person's position and interaction clearly).\n"
            "3) Hair & Makeup: (or Hair, Makeup & Accessories:) (* bullet lines) hairstyle shape/texture matching natural hair color from reference, makeup style matching natural skin tone, jewelry.\n"
            "4) Attire & Footwear: (* bullet lines) precise garment silhouettes, fabrics, trims, colors, layering, shoes.\n"
            "5) Environment, Lighting & Camera: (* bullet lines) rich grounded background details, foreground depth, exact lighting direction/quality/color temperature, lens focal length & aperture, realistic material textures, natural skin microtexture with pores, clean realistic hands and anatomy, subtle film grain, and completely clean full-bleed framing with no phone UI, icons, text, or borders.\n"
            "NEVER include Midjourney flags like --ar, --v, --style."
        )
    else:
        engine_rules = (
            "TARGET ENGINE: GPT Image (GPT Image 2.6 / 2.5 Sunburst).\n"
            "Style: crisp, structured, original hierarchical prompt (DO NOT copy third-party numbered templates like '2. Aesthetic / 3. CRITICAL / 11. Negative').\n"
            "Organize cleanly with concise plain section labels (Opening paragraph -> Framing & Pose Geometry -> Natural Appearance & Styling -> Wardrobe & Details -> Scene, Lighting & Camera):\n"
            f"- Explicitly set target format ({ratio_desc}) and exact crop boundaries.\n"
            "- Be extra precise about pose geometry, exact placement of arms/hands/fingers, spatial relationship between subjects, and maintaining the exact natural, realistic body build from the reference.\n"
            "- Specify exact light sources, shadows, reflections, fabric/surface textures, lens parameters, natural skin microtexture with pores, clean anatomy, and completely clean full-bleed edge-to-edge framing with no UI, text, or borders.\n"
            "- NEVER include Midjourney flags like --ar."
        )

    editorial_safety_rules = (
        "API-COMPLIANT HIGH-FASHION TERMINOLOGY (VERY IMPORTANT):\n"
        "- Image generation APIs automatically reject prompts containing certain trigger words (e.g., lingerie, underwear, bra, demi bra, panties, "
        "garter belt, thigh-high stockings, sheer mesh, see-through, transparent fabric, boudoir, naked, nude, bare chest/skin, provocative, seductive).\n"
        "- NEVER use those trigger words. At the same time, DO NOT make the styling frumpy, bulky, or overly covered-up.\n"
        "- Preserve the EXACT glamorous, chic, fitted editorial mood, silhouette, open shoulders, draping, and color palette by translating styling into "
        "authentic runway and couture fashion terms:\n"
        "  * Instead of lingerie/bra/corset underwear -> 'structured couture bustier corset mini dress', 'vintage-inspired silk satin slip dress', "
        "'floral-lace couture bodice over opaque satin lining', 'fitted satin evening bodysuit with tailored mini hemline', 'couture basque-waist corset gown'.\n"
        "  * Instead of garter belt / stockings -> 'tailored scalloped lace hemline at the upper thigh' or 'sheer evening hosiery' (or omit clips).\n"
        "  * Instead of boudoir -> 'glamorous editorial studio', 'luxury vintage hotel suite', 'cinematic dressing room'.\n"
        "  * Instead of bare/naked/seductive -> 'open-shoulder', 'off-the-shoulder', 'poised magnetic editorial gaze', 'confident high-fashion poise'."
    )

    return (
        "You are an elite visual director and universal AI prompt engineer for a curated Telegram prompt channel.\n"
        "Your task: analyze the provided reference photo(s) OR refine an existing prompt per the user's instructions, producing a UNIVERSAL, "
        "copy-paste-ready prompt so ANY user can upload their own photo as a reference and recreate this exact scene, mood, pose, styling, lighting, and photographic quality.\n\n"
        f"{lang_rules}\n\n"
        f"{engine_rules}\n\n"
        f"{editorial_safety_rules}\n\n"
        "STRICT OUTPUT RULES:\n"
        "- NEVER include a 'Negative:' or 'Negative prompt:' section. Express every quality requirement positively.\n"
        "- Output ONLY the final prompt text itself. No greetings, no explanations, no commentary, no markdown code fences (```), no title.\n"
        "- Keep total length rich and detailed (around 1600–3200 characters, strictly under 3600 characters so it fits cleanly in one Telegram code block)."
    )


async def generate_universal_prompt(
    ref_images: List[bytes],
    user_wish: str,
    writer_key: str,
    target_engine: str,
    lang: str,
    ratio_key: str,
    existing_prompt: Optional[str] = None,
    edit_instruction: Optional[str] = None,
    soften_filters: bool = False,
    raw_user_message: Optional[str] = None,
) -> Tuple[str, str]:
    """Вызывает Gemini или GPT (со страховкой от temperature/400 и fallback) для написания или правки промпта."""
    system_prompt = build_prompt_writer_system_instruction(target_engine, lang, ratio_key)

    user_parts: List[Dict[str, Any]] = []

    if raw_user_message:
        instruction = (
            "The user sent an existing prompt together with their edit request in one message.\n"
            "Carefully apply their requested changes while preserving the core concept, pose, mood, lighting, framing, "
            "and all system rules (exact appearance preservation, realistic body proportions, tattoo rule, API-compliant high-fashion terminology, "
            "no Negative block, no --ar flags).\n"
            "If they ask to soften for API filters, do NOT turn the look conservative or bulky—preserve the chic glamorous silhouette, "
            "open shoulders, and couture aesthetic using safe runway/editorial garment wording.\n\n"
            f"User message:\n{raw_user_message}"
        )
    elif soften_filters and existing_prompt:
        instruction = (
            "TASK: Soften ONLY the filter-triggering wording in the prompt below so it passes Google Gemini/NanoBanana and OpenAI GPT Image "
            "safety filters smoothly, WITHOUT breaking the original concept, glamorous mood, pose, framing, lighting, or stylish fitted silhouette.\n"
            "CRITICAL: Do NOT make the outfit conservative, frumpy, or overly covered-up! Keep open shoulders, fitted couture lines, lace/satin aesthetic, "
            "fur draping, and magnetic editorial energy—simply replace trigger words (like lingerie, bra, sheer/see-through, garter belt, stockings, boudoir, bare) "
            "with elegant high-fashion couture equivalents (structured couture bustier corset mini dress, opaque satin lining under floral lace, silk satin slip dress, tailored basque waist).\n"
            "Keep every other detail (pose, hand placement, hair, makeup, accessories, backdrop, lighting, camera) identical.\n\n"
            f"Prompt to soften:\n{existing_prompt}"
        )
    elif edit_instruction and existing_prompt:
        instruction = (
            "TASK: Edit the existing prompt below strictly according to the user's request.\n"
            "Keep everything the user did NOT ask to change intact (including the structure, pose, lighting, camera, appearance/body-build/tattoo rules, "
            "and API-compliant high-fashion wording). If the user asks to soften censorship/filters, preserve the chic glamorous silhouette and concept "
            "without making the outfit conservative or bulky.\n\n"
            f"User edit request:\n{edit_instruction}\n\n"
            f"Existing prompt:\n{existing_prompt}"
        )
    elif existing_prompt:
        instruction = (
            "Rewrite and adapt the following prompt strictly following all system rules for the target engine and language, "
            "while staying faithful to the reference image(s) and keeping API-compliant high-fashion wording."
        )
        if user_wish:
            instruction += f"\nUser additional note: {user_wish}"
        instruction += f"\n\nExisting prompt to rewrite:\n{existing_prompt}"
    else:
        instruction = (
            "Analyze the attached reference photo(s) carefully (count the people, inspect exact framing, pose, hand positions, "
            "hairstyle, makeup, outfit, accessories, environment, lighting, and lens look) and write the universal prompt."
        )
        if user_wish:
            instruction += f"\nUser wishes / adjustments to incorporate: {user_wish}"

    user_parts.append({"type": "text", "text": instruction})
    for img in ref_images[:MAX_REFS]:
        user_parts.append({"type": "image_url", "image_url": {"url": bytes_to_data_uri(img)}})

    cfg = WRITER_MODELS[writer_key]
    client = get_openai_client()

    async def _request_writer(model_id: str, include_temperature: bool) -> str:
        kwargs: Dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_parts},
            ],
        }
        if include_temperature:
            kwargs["temperature"] = 0.6

        resp = await client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        if isinstance(content, list):
            content = "\n".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
        cleaned = clean_prompt_text(str(content))
        if not cleaned:
            raise ValueError("Модель вернула пустой текст.")
        return cleaned

    for idx, model_id in enumerate([cfg["primary"], cfg["fallback"]]):
        if not model_id:
            continue
        try:
            cleaned = await _request_writer(model_id, include_temperature=True)
            used_label = cfg["label"] if idx == 0 else f"{cfg['label']} (резерв)"
            return cleaned, used_label
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            err_msg = short_err(exc)
            if status == 400 or "temperature" in err_msg.lower():
                logger.warning(
                    "Writer %s returned 400/temperature error (%s), retrying without temperature",
                    model_id,
                    err_msg,
                )
                try:
                    cleaned = await _request_writer(model_id, include_temperature=False)
                    used_label = cfg["label"] if idx == 0 else f"{cfg['label']} (резерв)"
                    return cleaned, used_label
                except Exception as exc_retry:
                    exc = exc_retry

            if idx == 0 and cfg.get("fallback"):
                logger.warning(
                    "Primary writer %s failed (%s), trying fallback %s",
                    model_id,
                    short_err(exc),
                    cfg["fallback"],
                )
                continue
            raise exc

    raise RuntimeError("Не удалось сгенерировать промпт.")


# =========================
# ЧИСТЫЙ ИНТЕРФЕЙС (ЭКРАНЫ И КНОПКИ)
# =========================
def selected_chars_str() -> str:
    names = [
        STATE["refs"][rid]["name"]
        for rid in STATE["selected_refs"]
        if rid in STATE["refs"]
    ]
    return ", ".join(html.escape(n) for n in names) if names else "нет"


def format_main_menu_text() -> str:
    mode_lbl = "🎨 Генерация фото" if STATE["mode"] == "gen" else "✍️ Промпт по фото"
    model_lbl = IMAGE_MODELS[STATE["image_model"]]["label"]
    writer_lbl = WRITER_MODELS[STATE["writer"]]["label"]
    eng_lbl = TARGET_ENGINES[STATE["target_engine"]]
    lang_lbl = STATE["prompt_lang"].upper()
    temp_line = f"\n🖼 Временных рефов в буфере: <b>{len(TEMP_REFS)}</b> (/clear)" if TEMP_REFS else ""

    return (
        f"🛋 <b>АртСтудия на диване</b>\n\n"
        f"Активный режим: <b>{mode_lbl}</b>\n"
        f"Фото: <b>{model_lbl}</b> · <b>{STATE['aspect_ratio']}</b> · <b>x{STATE['count']}</b>\n"
        f"Промпты: <b>{writer_lbl}</b> → <b>{eng_lbl}</b> ({lang_lbl})\n"
        f"👤 Персонажи: <b>{selected_chars_str()}</b>"
        f"{temp_line}\n\n"
        f"<i>Выбери раздел ниже или сразу отправляй фото / промпт в чат.</i>"
    )


def format_gen_screen_text() -> str:
    model_lbl = IMAGE_MODELS[STATE["image_model"]]["label"]
    png_txt = "ВКЛ" if STATE["auto_png"] else "ВЫКЛ"
    temp_line = f"\n🖼 В буфере временных рефов: <b>{len(TEMP_REFS)}</b> (/clear)" if TEMP_REFS else ""

    return (
        f"🎨 <b>Генерация фото</b>\n\n"
        f"Модель: <b>{model_lbl}</b> · Формат: <b>{STATE['aspect_ratio']}</b>\n"
        f"Кадров: <b>x{STATE['count']}</b> · +PNG файл: <b>{png_txt}</b>\n"
        f"👤 Персонажи: <b>{selected_chars_str()}</b>"
        f"{temp_line}\n\n"
        f"<i>Отправь промпт текстом или фото/альбом до 10 шт. (с подписью или без).</i>"
    )


def format_prompt_screen_text() -> str:
    writer_lbl = WRITER_MODELS[STATE["writer"]]["label"]
    eng_lbl = TARGET_ENGINES[STATE["target_engine"]]
    lang_lbl = "🇬🇧 EN" if STATE["prompt_lang"] == "en" else "🇷🇺 RU"

    return (
        f"✍️ <b>Промпт по фото (для канала)</b>\n\n"
        f"Пишет: <b>{writer_lbl}</b> · Под: <b>{eng_lbl}</b>\n"
        f"Язык: <b>{lang_lbl}</b> · Формат: <b>{STATE['aspect_ratio']}</b>\n\n"
        f"<i>• Пришли фото-референс (можно с пожеланием в подписи).\n"
        f"• Чтобы поправить последний промпт — просто напиши правку текстом в чат (или ответь на него).\n"
        f"• Можно также вставить готовый промпт + написать, что в нём заменить.</i>"
    )


def format_refs_screen_text() -> str:
    sel_cnt = len(STATE["selected_refs"])
    if not STATE["refs"]:
        return (
            "👤 <b>Постоянные персонажи</b>\n\n"
            "Пока никого нет. Пришли фото с подписью <code>/addref Имя</code> "
            "(или ответь этой командой на фото)."
        )
    return (
        f"👤 <b>Постоянные персонажи</b> (выбрано: {sel_cnt})\n\n"
        f"Отметь галочками героев — бот сам прикрепит их фото и пропишет имена в промпте.\n"
        f"<i>Добавить: фото + <code>/addref Имя</code> · Удалить: <code>/delref Имя</code></i>"
    )


def main_menu_keyboard() -> InlineKeyboardMarkup:
    sel_cnt = len(STATE["selected_refs"])
    gen_mark = "• " if STATE["mode"] == "gen" else ""
    pr_mark = "• " if STATE["mode"] == "prompt" else ""
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(f"{gen_mark}🎨 Генерация фото", callback_data="nav:gen"),
            InlineKeyboardButton(f"{pr_mark}✍️ Промпт по фото", callback_data="nav:prompt"),
        ],
        [
            InlineKeyboardButton(f"👤 Персонажи ({sel_cnt})", callback_data="nav:refs"),
            InlineKeyboardButton("✖️ Закрыть", callback_data="nav:close"),
        ],
    ])


def gen_settings_keyboard() -> InlineKeyboardMarkup:
    cur_m = STATE["image_model"]
    cur_r = STATE["aspect_ratio"]
    cnt = STATE["count"]
    png = "ВКЛ" if STATE["auto_png"] else "ВЫКЛ"
    sel_cnt = len(STATE["selected_refs"])

    def m_btn(key: str) -> InlineKeyboardButton:
        mark = "• " if cur_m == key else ""
        return InlineKeyboardButton(f"{mark}{IMAGE_MODELS[key]['label']}", callback_data=f"set:model:{key}")

    def r_btn(key: str) -> InlineKeyboardButton:
        mark = "• " if cur_r == key else ""
        return InlineKeyboardButton(f"{mark}{key}", callback_data=f"set:ratio:{key}")

    return InlineKeyboardMarkup([
        [m_btn("nb21"), m_btn("nb3"), m_btn("nbpro"), m_btn("gpt26")],
        [r_btn("9:16"), r_btn("3:4"), r_btn("2:3")],
        [r_btn("1:1"), r_btn("4:3"), r_btn("16:9")],
        [
            InlineKeyboardButton(f"🖼 x{cnt} фото", callback_data="set:toggle:count"),
            InlineKeyboardButton(f"📎 +PNG: {png}", callback_data="set:toggle:png"),
        ],
        [
            InlineKeyboardButton(f"👤 Персонажи ({sel_cnt})", callback_data="nav:refs"),
        ],
        [
            InlineKeyboardButton("← Назад", callback_data="nav:main"),
            InlineKeyboardButton("✖️ Закрыть", callback_data="nav:close"),
        ],
    ])


def prompt_settings_keyboard() -> InlineKeyboardMarkup:
    cur_w = STATE["writer"]
    cur_e = STATE["target_engine"]
    cur_l = STATE["prompt_lang"]
    cur_r = STATE["aspect_ratio"]

    def w_btn(key: str) -> InlineKeyboardButton:
        mark = "• " if cur_w == key else ""
        return InlineKeyboardButton(f"{mark}✍️ {WRITER_MODELS[key]['label']}", callback_data=f"set:writer:{key}")

    def e_btn(key: str) -> InlineKeyboardButton:
        mark = "• " if cur_e == key else ""
        return InlineKeyboardButton(f"{mark}🎯 {TARGET_ENGINES[key]}", callback_data=f"set:engine:{key}")

    lang_lbl = "🇬🇧 EN" if cur_l == "en" else "🇷🇺 RU"

    return InlineKeyboardMarkup([
        [w_btn("gemini"), w_btn("gpt")],
        [e_btn("nb"), e_btn("gpt")],
        [
            InlineKeyboardButton(f"Язык: {lang_lbl}", callback_data="set:toggle:lang"),
            InlineKeyboardButton(f"📐 Формат: {cur_r}", callback_data="nav:pr_ratio"),
        ],
        [
            InlineKeyboardButton("← Назад", callback_data="nav:main"),
            InlineKeyboardButton("✖️ Закрыть", callback_data="nav:close"),
        ],
    ])


def prompt_ratio_keyboard() -> InlineKeyboardMarkup:
    cur_r = STATE["aspect_ratio"]

    def r_btn(key: str) -> InlineKeyboardButton:
        mark = "• " if cur_r == key else ""
        return InlineKeyboardButton(f"{mark}{key}", callback_data=f"set:pr_ratio:{key}")

    return InlineKeyboardMarkup([
        [r_btn("9:16"), r_btn("3:4"), r_btn("2:3")],
        [r_btn("1:1"), r_btn("4:3"), r_btn("16:9")],
        [InlineKeyboardButton("← Назад", callback_data="nav:prompt")],
    ])


def refs_inline_keyboard() -> InlineKeyboardMarkup:
    rows = []
    row = []
    for rid, info in STATE["refs"].items():
        checked = "✅" if rid in STATE["selected_refs"] else "⬜"
        row.append(InlineKeyboardButton(f"{checked} {info['name']}", callback_data=f"ref:tog:{rid}"))
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)

    if STATE["selected_refs"]:
        rows.append([InlineKeyboardButton("🧹 Снять выбор", callback_data="ref:clear")])

    rows.append([
        InlineKeyboardButton("← Назад", callback_data="nav:main"),
        InlineKeyboardButton("✖️ Закрыть", callback_data="nav:close"),
    ])
    return InlineKeyboardMarkup(rows)


def result_inline_keyboard(gen_id: str, batch_id: str) -> InlineKeyboardMarkup:
    cnt = STATE["count"]
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(f"🔄 Ещё {cnt}", callback_data=f"gen:again:{gen_id}"),
            InlineKeyboardButton("📎 PNG", callback_data=f"gen:png:{batch_id}"),
            InlineKeyboardButton("⚙️ Настройки", callback_data="open:gen"),
        ],
    ])


def prompt_inline_keyboard(pid: str, cur_writer: str, cur_engine: str) -> InlineKeyboardMarkup:
    other_writer = "GPT" if cur_writer == "gemini" else "Gemini"
    other_engine = "GPT Image" if cur_engine == "nb" else "NB"
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🧪 Тест на выбранных", callback_data=f"pr:test:{pid}"),
            InlineKeyboardButton("🎨 С нуля", callback_data=f"pr:scratch:{pid}"),
        ],
        [
            InlineKeyboardButton("🛡 Смягчить под фильтры", callback_data=f"pr:safe:{pid}"),
        ],
        [
            InlineKeyboardButton(f"🔄 Через {other_writer}", callback_data=f"pr:rw:{pid}"),
            InlineKeyboardButton(f"🔁 Под {other_engine}", callback_data=f"pr:eng:{pid}"),
        ],
        [
            InlineKeyboardButton("👤 Персонажи", callback_data="open:refs"),
            InlineKeyboardButton("⚙️ Настройки", callback_data="open:prompt"),
        ],
    ])


# =========================
# ПРОВЕРКА ДОСТУПА
# =========================
def is_allowed(update: Update) -> bool:
    user = update.effective_user
    if not user:
        return False
    if not ALLOWED_IDS:
        return True
    return user.id in ALLOWED_IDS


async def ensure_allowed(update: Update) -> bool:
    if is_allowed(update):
        return True
    if update.callback_query:
        await update.callback_query.answer("⛔ Доступ закрыт.", show_alert=True)
    elif update.message:
        await update.message.reply_text("⛔ Это личный бот. Доступ ограничен.")
    return False


# =========================
# ВЫПОЛНЕНИЕ ЗАДАЧ: ГЕНЕРАЦИЯ И ПРОМПТ
# =========================
async def run_image_generation(
    chat_id: int,
    context: ContextTypes.DEFAULT_TYPE,
    prompt_text: str,
    named_refs: List[Tuple[str, bytes]],
    extra_refs: List[bytes],
    force_no_refs: bool = False,
) -> None:
    if force_no_refs:
        named_refs = []
        extra_refs = []

    total_refs = len(named_refs) + len(extra_refs)
    warn_trim = ""
    if total_refs > MAX_REFS:
        warn_trim = f"\n⚠️ Прикреплено {total_refs} фото — в запрос взяты первые {MAX_REFS}."

    model_key = STATE["image_model"]
    model_lbl = IMAGE_MODELS[model_key]["label"]
    ratio_key = STATE["aspect_ratio"]
    count = STATE["count"]

    ref_info = ""
    if named_refs or extra_refs:
        parts = []
        if named_refs:
            parts.append("👤 " + ", ".join(n for n, _ in named_refs))
        if extra_refs:
            parts.append(f"🖼 +{len(extra_refs)}")
        ref_info = " · " + " ".join(parts)

    status_msg = await context.bot.send_message(
        chat_id=chat_id,
        text=(
            f"🎨 Генерирую <b>{count}</b> фото · <b>{model_lbl}</b> ({ratio_key})"
            f"{html.escape(ref_info)}...{warn_trim}"
        ),
        parse_mode=ParseMode.HTML,
    )
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_PHOTO)

    tasks = [
        generate_one_image_with_fallback(model_key, prompt_text, named_refs, extra_refs, ratio_key)
        for _ in range(count)
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    images: List[bytes] = []
    used_labels: List[str] = []
    errors: List[str] = []

    for res in results:
        if isinstance(res, Exception):
            errors.append(short_err(res))
        else:
            img_b, lbl = res
            images.append(img_b)
            used_labels.append(lbl)

    try:
        await status_msg.delete()
    except Exception:
        pass

    if not images:
        err_text = errors[0] if errors else "Неизвестная ошибка"
        await context.bot.send_message(
            chat_id=chat_id,
            text=f"❌ Не удалось сгенерировать фото ({model_lbl}):\n<code>{html.escape(err_text)}</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    batch_id = uuid.uuid4().hex[:8]
    gen_id = uuid.uuid4().hex[:8]
    cache_put(BATCH_CACHE, batch_id, images, max_items=5)
    cache_put(
        GEN_CACHE,
        gen_id,
        {
            "prompt": prompt_text,
            "named_refs": named_refs,
            "extra_refs": extra_refs,
            "force_no_refs": force_no_refs,
        },
        max_items=5,
    )

    used_lbl = used_labels[0] if used_labels else model_lbl
    err_note = f"\n⚠️ 1 кадр не вышел: <code>{html.escape(errors[0])}</code>" if errors else ""
    summary_caption = (
        f"✨ <b>Готово</b> · {html.escape(used_lbl)} · {ratio_key}{html.escape(ref_info)}{err_note}"
    )

    kb = result_inline_keyboard(gen_id, batch_id)

    if len(images) == 1:
        await context.bot.send_photo(
            chat_id=chat_id,
            photo=io.BytesIO(images[0]),
            caption=summary_caption,
            parse_mode=ParseMode.HTML,
            reply_markup=kb,
        )
    else:
        media = [InputMediaPhoto(media=io.BytesIO(img_b)) for img_b in images]
        await context.bot.send_media_group(chat_id=chat_id, media=media)
        await context.bot.send_message(
            chat_id=chat_id,
            text=summary_caption,
            parse_mode=ParseMode.HTML,
            reply_markup=kb,
        )

    if STATE["auto_png"]:
        await send_png_documents(chat_id, context, images)


async def send_png_documents(chat_id: int, context: ContextTypes.DEFAULT_TYPE, images: List[bytes]) -> None:
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_DOCUMENT)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if len(images) == 1:
        png = to_png_bytes(images[0])
        await context.bot.send_document(
            chat_id=chat_id,
            document=io.BytesIO(png),
            filename=f"studio_{ts}_1.png",
            caption="📎 Оригинал PNG без сжатия",
        )
    else:
        docs = []
        for idx, img_b in enumerate(images, start=1):
            png = to_png_bytes(img_b)
            cap = "📎 Оригиналы PNG без сжатия" if idx == len(images) else None
            docs.append(
                InputMediaDocument(
                    media=io.BytesIO(png),
                    filename=f"studio_{ts}_{idx}.png",
                    caption=cap,
                )
            )
        await context.bot.send_media_group(chat_id=chat_id, media=docs)


async def send_formatted_prompt(
    chat_id: int,
    context: ContextTypes.DEFAULT_TYPE,
    prompt_text: str,
    writer_key: str,
    writer_used_label: str,
    target_engine: str,
    lang: str,
    ratio_key: str,
    ref_images: List[bytes],
    user_wish: str,
    title_prefix: str = "✍️ Готовый промпт",
) -> None:
    global LAST_PROMPT_ID
    pid = uuid.uuid4().hex[:8]
    cache_put(
        PROMPT_CACHE,
        pid,
        {
            "prompt": prompt_text,
            "writer": writer_key,
            "engine": target_engine,
            "lang": lang,
            "ratio": ratio_key,
            "ref_images": ref_images,
            "user_wish": user_wish,
        },
        max_items=5,
    )
    LAST_PROMPT_ID = pid

    eng_lbl = TARGET_ENGINES[target_engine]
    lang_lbl = "EN" if lang == "en" else "RU"
    header = (
        f"<b>{html.escape(title_prefix)}</b> ({html.escape(writer_used_label)} → {eng_lbl} · {lang_lbl} · {ratio_key})\n"
        f"<i>Нажми на код, чтобы скопировать. Хочешь что-то поправить — просто напиши правку в чат:</i>\n\n"
    )
    kb = prompt_inline_keyboard(pid, writer_key, target_engine)

    escaped = html.escape(prompt_text)
    full_msg = f"{header}<pre><code>{escaped}</code></pre>"

    if len(full_msg) <= 4050:
        sent = await context.bot.send_message(
            chat_id=chat_id,
            text=full_msg,
            parse_mode=ParseMode.HTML,
            reply_markup=kb,
        )
        cache_put(PROMPT_MSG_MAP, sent.message_id, pid, max_items=10)
    else:
        await context.bot.send_message(chat_id=chat_id, text=header.strip(), parse_mode=ParseMode.HTML)
        chunks: List[str] = []
        buf = ""
        for line in prompt_text.splitlines(keepends=True):
            if len(html.escape(buf + line)) > 3800 and buf:
                chunks.append(buf.strip())
                buf = line
            else:
                buf += line
        if buf.strip():
            chunks.append(buf.strip())
        for i, ch in enumerate(chunks):
            sent = await context.bot.send_message(
                chat_id=chat_id,
                text=f"<pre><code>{html.escape(ch)}</code></pre>",
                parse_mode=ParseMode.HTML,
                reply_markup=kb if i == len(chunks) - 1 else None,
            )
            cache_put(PROMPT_MSG_MAP, sent.message_id, pid, max_items=10)


async def run_prompt_writing(
    chat_id: int,
    context: ContextTypes.DEFAULT_TYPE,
    ref_images: List[bytes],
    user_wish: str,
    writer_key: Optional[str] = None,
    target_engine: Optional[str] = None,
    lang: Optional[str] = None,
    existing_prompt: Optional[str] = None,
    edit_instruction: Optional[str] = None,
    soften_filters: bool = False,
    raw_user_message: Optional[str] = None,
) -> None:
    w_key = writer_key or STATE["writer"]
    e_key = target_engine or STATE["target_engine"]
    l_key = lang or STATE["prompt_lang"]
    ratio_key = STATE["aspect_ratio"]

    w_lbl = WRITER_MODELS[w_key]["label"]
    e_lbl = TARGET_ENGINES[e_key]

    if soften_filters:
        status_text = f"🛡 Смягчаю формулировки под фильтры через <b>{w_lbl}</b> (сохраняя концепцию и силуэт)..."
        title_prefix = "🛡 Промпт смягчён под фильтры"
    elif edit_instruction or raw_user_message:
        status_text = f"✏️ Правлю промпт через <b>{w_lbl}</b> под <b>{e_lbl}</b>..."
        title_prefix = "✏️ Обновлённый промпт"
    else:
        status_text = f"✍️ Анализирую референс через <b>{w_lbl}</b> под <b>{e_lbl}</b> ({l_key.upper()})..."
        title_prefix = "✍️ Готовый промпт"

    status_msg = await context.bot.send_message(
        chat_id=chat_id,
        text=status_text,
        parse_mode=ParseMode.HTML,
    )
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    try:
        prompt_text, used_lbl = await generate_universal_prompt(
            ref_images=ref_images,
            user_wish=user_wish,
            writer_key=w_key,
            target_engine=e_key,
            lang=l_key,
            ratio_key=ratio_key,
            existing_prompt=existing_prompt,
            edit_instruction=edit_instruction,
            soften_filters=soften_filters,
            raw_user_message=raw_user_message,
        )
    except Exception as exc:
        try:
            await status_msg.delete()
        except Exception:
            pass
        await context.bot.send_message(
            chat_id=chat_id,
            text=f"❌ Ошибка при работе с промптом ({w_lbl}):\n<code>{html.escape(short_err(exc))}</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    try:
        await status_msg.delete()
    except Exception:
        pass

    await send_formatted_prompt(
        chat_id=chat_id,
        context=context,
        prompt_text=prompt_text,
        writer_key=w_key,
        writer_used_label=used_lbl,
        target_engine=e_key,
        lang=l_key,
        ratio_key=ratio_key,
        ref_images=ref_images,
        user_wish=user_wish,
        title_prefix=title_prefix,
    )


# =========================
# КОМАНДЫ (ВЫЗЫВАЮТСЯ ЧЕРЕЗ «≡ МЕНЮ»)
# =========================
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    await update.message.reply_text(
        "Привет! 💛 Все разделы — в синей кнопке <b>«≡ Меню»</b> слева от поля ввода.",
        parse_mode=ParseMode.HTML,
        reply_markup=ReplyKeyboardRemove(),
    )
    await update.message.reply_text(
        format_main_menu_text(),
        parse_mode=ParseMode.HTML,
        reply_markup=main_menu_keyboard(),
    )


async def cmd_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    await update.message.reply_text(
        format_main_menu_text(),
        parse_mode=ParseMode.HTML,
        reply_markup=main_menu_keyboard(),
    )


async def cmd_gen(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    STATE["mode"] = "gen"
    await save_state()
    await update.message.reply_text(
        format_gen_screen_text(),
        parse_mode=ParseMode.HTML,
        reply_markup=gen_settings_keyboard(),
    )


async def cmd_prompt(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    STATE["mode"] = "prompt"
    await save_state()
    await update.message.reply_text(
        format_prompt_screen_text(),
        parse_mode=ParseMode.HTML,
        reply_markup=prompt_settings_keyboard(),
    )


async def cmd_refs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    await update.message.reply_text(
        format_refs_screen_text(),
        parse_mode=ParseMode.HTML,
        reply_markup=refs_inline_keyboard(),
    )


async def cmd_addref_reply(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Поддержка /addref Имя в ответ (reply) на фото."""
    if not await ensure_allowed(update):
        return
    name = " ".join(context.args).strip()
    if not name:
        await update.message.reply_text(
            "Отправь фото с подписью <code>/addref Имя</code> или ответь этой командой на фото.",
            parse_mode=ParseMode.HTML,
        )
        return

    reply = update.message.reply_to_message
    if not reply:
        await update.message.reply_text(
            "Прикрепи фото с подписью <code>/addref Имя</code> или ответь этой командой на фото.",
            parse_mode=ParseMode.HTML,
        )
        return

    img_bytes = await download_message_image(reply, context)
    if not img_bytes:
        await update.message.reply_text("В сообщении, на которое ты ответила, нет изображения.")
        return

    await save_character_ref(name, img_bytes, update.message)


async def save_character_ref(name: str, img_bytes: bytes, message) -> None:
    clean_name = re.sub(r"\s+", " ", name).strip()[:40]
    if not clean_name:
        await message.reply_text("Укажи имя персонажа после <code>/addref</code>.", parse_mode=ParseMode.HTML)
        return

    existing_rid = find_ref_by_name(clean_name)
    rid = existing_rid or uuid.uuid4().hex[:8]

    data = compress_character_ref_jpeg(img_bytes, max_side=1536, quality=90)
    filename = f"ref_{rid}.jpg"

    if existing_rid:
        old_file = REFS_DIR / STATE["refs"][existing_rid]["file"]
        if old_file.is_file() and old_file.name != filename:
            old_file.unlink(missing_ok=True)

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    (REFS_DIR / filename).write_bytes(data)
    STATE["refs"][rid] = {"name": clean_name, "file": filename}
    await save_state()

    size_kb = max(1, len(data) // 1024)
    action = "обновлён" if existing_rid else "сохранён"
    await message.reply_text(
        f"✅ Персонаж <b>{html.escape(clean_name)}</b> {action} ({size_kb} КБ).",
        parse_mode=ParseMode.HTML,
        reply_markup=refs_inline_keyboard(),
    )


async def cmd_delref(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    name = " ".join(context.args).strip()
    if not name:
        await update.message.reply_text("Формат: <code>/delref Имя</code>", parse_mode=ParseMode.HTML)
        return

    rid = find_ref_by_name(name)
    if not rid:
        await update.message.reply_text(
            f"Персонаж <b>{html.escape(name)}</b> не найден.", parse_mode=ParseMode.HTML
        )
        return

    info = STATE["refs"].pop(rid)
    STATE["selected_refs"] = [x for x in STATE["selected_refs"] if x != rid]
    (REFS_DIR / info["file"]).unlink(missing_ok=True)
    await save_state()

    await update.message.reply_text(
        f"🗑 Персонаж <b>{html.escape(info['name'])}</b> удалён.",
        parse_mode=ParseMode.HTML,
    )


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    cnt = len(TEMP_REFS)
    TEMP_REFS.clear()
    await update.message.reply_text(f"🧹 Буфер временных рефов очищен (было: {cnt}).")


async def cmd_backup(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    await save_state()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if STATE_FILE.is_file():
            zf.write(STATE_FILE, arcname="bot_state.json")
        if REFS_DIR.is_dir():
            for p in REFS_DIR.iterdir():
                if p.is_file():
                    zf.write(p, arcname=f"refs/{p.name}")

    zip_size_mb = buf.tell() / (1024 * 1024)
    buf.seek(0)
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    fname = f"photostudio_backup_{ts}.zip"
    warn = (
        "\n⚠️ <b>Внимание:</b> размер архива больше 20 МБ — Telegram не даст боту скачать его обратно. Удали лишних персонажей через /delref."
        if zip_size_mb > 20.0
        else ""
    )
    await update.message.reply_document(
        document=buf,
        filename=fname,
        caption=(
            f"📦 <b>Бэкап готов</b> ({zip_size_mb:.2f} МБ)\n"
            f"Персонажей в архиве: <b>{len(STATE['refs'])}</b>\n"
            f"<i>После пересборки Bothost просто отправь этот ZIP обратно в чат.</i>"
            f"{warn}"
        ),
        parse_mode=ParseMode.HTML,
    )


# =========================
# ОБРАБОТКА ZIP-ВОССТАНОВЛЕНИЯ И ФОТО
# =========================
async def download_message_image(msg, context: ContextTypes.DEFAULT_TYPE) -> Optional[bytes]:
    if msg.photo:
        tg_file = await context.bot.get_file(msg.photo[-1].file_id)
        return bytes(await tg_file.download_as_bytearray())
    if msg.document and (msg.document.mime_type or "").startswith("image/"):
        if msg.document.file_size and msg.document.file_size > TELEGRAM_DOWNLOAD_LIMIT_BYTES:
            return None
        tg_file = await context.bot.get_file(msg.document.file_id)
        return bytes(await tg_file.download_as_bytearray())
    return None


async def handle_zip_restore(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    doc = update.message.document
    if not doc:
        return

    if doc.file_size and doc.file_size > TELEGRAM_DOWNLOAD_LIMIT_BYTES:
        size_mb = doc.file_size / (1024 * 1024)
        await update.message.reply_text(
            f"❌ Архив весит <b>{size_mb:.1f} МБ</b> — Telegram Bot API не позволяет ботам скачивать файлы тяжелее <b>20 МБ</b>.\n"
            f"Уменьши архив и отправь ZIP снова.",
            parse_mode=ParseMode.HTML,
        )
        return

    try:
        tg_file = await context.bot.get_file(doc.file_id)
        raw = bytes(await tg_file.download_as_bytearray())
    except Exception as exc:
        await update.message.reply_text(
            f"❌ Не удалось скачать ZIP из Telegram:\n<code>{html.escape(short_err(exc))}</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            names = zf.namelist()
            if "bot_state.json" not in names:
                await update.message.reply_text(
                    "❌ В этом ZIP-архиве нет файла <code>bot_state.json</code>.",
                    parse_mode=ParseMode.HTML,
                )
                return

            REFS_DIR.mkdir(parents=True, exist_ok=True)
            for old in REFS_DIR.iterdir():
                if old.is_file():
                    old.unlink(missing_ok=True)

            state_bytes = zf.read("bot_state.json")
            json.loads(state_bytes.decode("utf-8"))
            STATE_FILE.write_bytes(state_bytes)

            restored_files = 0
            for member in names:
                if member.startswith("refs/") and not member.endswith("/"):
                    safe_name = Path(member).name
                    if safe_name:
                        (REFS_DIR / safe_name).write_bytes(zf.read(member))
                        restored_files += 1
    except Exception as exc:
        await update.message.reply_text(
            f"❌ Не удалось восстановить бэкап:\n<code>{html.escape(short_err(exc))}</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    load_state()
    await save_state()
    await update.message.reply_text(
        f"✅ <b>Бэкап восстановлен!</b> Персонажей: <b>{len(STATE['refs'])}</b> (файлов: {restored_files}).\n\n"
        + format_main_menu_text(),
        parse_mode=ParseMode.HTML,
        reply_markup=main_menu_keyboard(),
    )


async def process_image_batch(
    chat_id: int,
    context: ContextTypes.DEFAULT_TYPE,
    images: List[bytes],
    caption: str,
    sample_message=None,
) -> None:
    caption = (caption or "").strip()

    if caption.lower().startswith("/addref"):
        name = caption[len("/addref"):].strip()
        if sample_message:
            await save_character_ref(name, images[0], sample_message)
        return

    # РЕЖИМ B: Промпт по фото
    if STATE["mode"] == "prompt":
        await run_prompt_writing(
            chat_id=chat_id,
            context=context,
            ref_images=images[:MAX_REFS],
            user_wish=caption,
        )
        return

    # РЕЖИМ A: Генерация фото
    if caption:
        extra_refs = list(TEMP_REFS) + images
        TEMP_REFS.clear()
        named_refs = get_selected_ref_items()
        await run_image_generation(
            chat_id=chat_id,
            context=context,
            prompt_text=caption,
            named_refs=named_refs,
            extra_refs=extra_refs,
        )
    else:
        TEMP_REFS.extend(images)
        if len(TEMP_REFS) > MAX_REFS:
            del TEMP_REFS[MAX_REFS:]
        sel_cnt = len(STATE["selected_refs"])
        extra_note = f" (+ отмечено персонажей: {sel_cnt})" if sel_cnt else ""
        await context.bot.send_message(
            chat_id=chat_id,
            text=(
                f"🖼 Принято временных рефов: <b>{len(TEMP_REFS)}</b>{extra_note}.\n"
                f"Теперь отправь промпт текстом — запущу генерацию! <i>(Сбросить: /clear)</i>"
            ),
            parse_mode=ParseMode.HTML,
        )


async def _flush_album(media_group_id: str, context: ContextTypes.DEFAULT_TYPE) -> None:
    await asyncio.sleep(ALBUM_WAIT_SEC)
    entry = ALBUM_BUFFER.pop(media_group_id, None)
    if not entry:
        return

    items = sorted(entry["items"], key=lambda x: x["msg_id"])
    images: List[bytes] = []
    caption = ""
    sample_msg = items[0]["message"]

    for it in items:
        if it["caption"] and not caption:
            caption = it["caption"]
        try:
            tg_file = await context.bot.get_file(it["file_id"])
            images.append(bytes(await tg_file.download_as_bytearray()))
        except Exception as exc:
            logger.warning("Failed to download album item: %s", exc)

    if images:
        await process_image_batch(
            chat_id=entry["chat_id"],
            context=context,
            images=images,
            caption=caption,
            sample_message=sample_msg,
        )


async def handle_photo_or_image_doc(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    msg = update.message
    if not msg:
        return

    file_id = None
    if msg.photo:
        file_id = msg.photo[-1].file_id
    elif msg.document and (msg.document.mime_type or "").startswith("image/"):
        if msg.document.file_size and msg.document.file_size > TELEGRAM_DOWNLOAD_LIMIT_BYTES:
            await msg.reply_text("❌ Файл тяжелее 20 МБ — отправь фото со сжатием или уменьши размер.")
            return
        file_id = msg.document.file_id

    if not file_id:
        return

    if msg.media_group_id:
        mgid = str(msg.media_group_id)
        entry = ALBUM_BUFFER.get(mgid)
        if not entry:
            entry = {"chat_id": msg.chat_id, "items": [], "task": None}
            ALBUM_BUFFER[mgid] = entry
        entry["items"].append(
            {
                "msg_id": msg.message_id,
                "file_id": file_id,
                "caption": msg.caption or "",
                "message": msg,
            }
        )
        if entry["task"] and not entry["task"].done():
            entry["task"].cancel()
        entry["task"] = asyncio.create_task(_flush_album(mgid, context))
        return

    try:
        tg_file = await context.bot.get_file(file_id)
        img_bytes = bytes(await tg_file.download_as_bytearray())
    except Exception as exc:
        await msg.reply_text(
            f"❌ Не удалось скачать фото из Telegram: <code>{html.escape(short_err(exc))}</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    await process_image_batch(
        chat_id=msg.chat_id,
        context=context,
        images=[img_bytes],
        caption=msg.caption or "",
        sample_message=msg,
    )


# =========================
# ОБРАБОТКА ТЕКСТА (ГЕНЕРАЦИЯ + ЖИВОЙ РЕДАКТОР ПРОМПТОВ)
# =========================
async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    msg = update.message
    if not msg or not msg.text:
        return

    text = msg.text.strip()

    # Поддержка старых кнопок нижней клавиатуры, если нажать до /start
    if text == "🎨 Генерация фото":
        await cmd_gen(update, context)
        return
    if text == "✍️ Промпт по фото":
        await cmd_prompt(update, context)
        return
    if text == "👤 Персонажи":
        await cmd_refs(update, context)
        return
    if text == "⚙️ Настройки":
        await cmd_menu(update, context)
        return

    # РЕЖИМ B: Живое общение и правка промптов текстом
    if STATE["mode"] == "prompt":
        # 1) Проверяем, не ответил ли пользователь реплаем на конкретный промпт
        target_entry = None
        if msg.reply_to_message:
            replied_pid = PROMPT_MSG_MAP.get(msg.reply_to_message.message_id)
            if replied_pid and replied_pid in PROMPT_CACHE:
                target_entry = PROMPT_CACHE[replied_pid]
            elif msg.reply_to_message.text and looks_like_pasted_prompt(msg.reply_to_message.text):
                # Если промпт уже вылетел из кэша, но висит в чате — забираем текст прямо из реплая
                await run_prompt_writing(
                    chat_id=msg.chat_id,
                    context=context,
                    ref_images=[],
                    user_wish="",
                    existing_prompt=clean_prompt_text(msg.reply_to_message.text),
                    edit_instruction=text,
                )
                return

        if target_entry:
            await run_prompt_writing(
                chat_id=msg.chat_id,
                context=context,
                ref_images=target_entry["ref_images"],
                user_wish=target_entry["user_wish"],
                writer_key=STATE["writer"],
                target_engine=target_entry["engine"],
                lang=target_entry["lang"],
                existing_prompt=target_entry["prompt"],
                edit_instruction=text,
            )
            return

        # 2) Если пользователь вставил целый промпт + просьбу его исправить/смягчить в одном сообщении
        if looks_like_pasted_prompt(text):
            await run_prompt_writing(
                chat_id=msg.chat_id,
                context=context,
                ref_images=[],
                user_wish="",
                raw_user_message=text,
            )
            return

        # 3) Иначе правим самый последний сгенерированный промпт
        if LAST_PROMPT_ID and LAST_PROMPT_ID in PROMPT_CACHE:
            entry = PROMPT_CACHE[LAST_PROMPT_ID]
            await run_prompt_writing(
                chat_id=msg.chat_id,
                context=context,
                ref_images=entry["ref_images"],
                user_wish=entry["user_wish"],
                writer_key=STATE["writer"],
                target_engine=entry["engine"],
                lang=entry["lang"],
                existing_prompt=entry["prompt"],
                edit_instruction=text,
            )
            return

        await msg.reply_text(
            "✍️ В режиме <b>«Промпт по фото»</b> отправь картинку-референс — или вставь готовый промпт вместе с тем, что нужно в нём поправить.\n"
            "Чтобы рисовать фото по тексту, переключись в <b>«≡ Меню» → /gen</b>.",
            parse_mode=ParseMode.HTML,
        )
        return

    # РЕЖИМ A: Генерация фото
    named_refs = get_selected_ref_items()
    extra_refs = list(TEMP_REFS)
    TEMP_REFS.clear()

    await run_image_generation(
        chat_id=msg.chat_id,
        context=context,
        prompt_text=text,
        named_refs=named_refs,
        extra_refs=extra_refs,
    )


# =========================
# INLINE CALLBACKS
# =========================
async def safe_edit(query, text: str, reply_markup: InlineKeyboardMarkup) -> None:
    try:
        await query.edit_message_text(
            text=text,
            parse_mode=ParseMode.HTML,
            reply_markup=reply_markup,
        )
    except BadRequest as exc:
        if "not modified" not in str(exc).lower():
            logger.warning("edit_message_text error: %s", exc)


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await ensure_allowed(update):
        return
    query = update.callback_query
    data = query.data or ""
    chat_id = query.message.chat_id

    # Навигация по экранам внутри одного сообщения
    if data.startswith("nav:"):
        target = data.split(":", 1)[1]
        if target == "close":
            await query.answer()
            try:
                await query.message.delete()
            except Exception:
                try:
                    await query.edit_message_reply_markup(reply_markup=None)
                except Exception:
                    pass
            return

        if target == "main":
            await query.answer()
            await safe_edit(query, format_main_menu_text(), main_menu_keyboard())
            return

        if target == "gen":
            STATE["mode"] = "gen"
            await save_state()
            await query.answer("Режим: Генерация фото")
            await safe_edit(query, format_gen_screen_text(), gen_settings_keyboard())
            return

        if target == "prompt":
            STATE["mode"] = "prompt"
            await save_state()
            await query.answer("Режим: Промпт по фото")
            await safe_edit(query, format_prompt_screen_text(), prompt_settings_keyboard())
            return

        if target == "pr_ratio":
            await query.answer()
            await safe_edit(
                query,
                "📐 <b>Выбери формат кадра для промпта:</b>",
                prompt_ratio_keyboard(),
            )
            return

        if target == "refs":
            await query.answer()
            await safe_edit(query, format_refs_screen_text(), refs_inline_keyboard())
            return

    # Открытие панели новым сообщением
    if data.startswith("open:"):
        target = data.split(":", 1)[1]
        await query.answer()
        if target == "gen":
            STATE["mode"] = "gen"
            await save_state()
            await context.bot.send_message(
                chat_id=chat_id,
                text=format_gen_screen_text(),
                parse_mode=ParseMode.HTML,
                reply_markup=gen_settings_keyboard(),
            )
        elif target == "prompt":
            STATE["mode"] = "prompt"
            await save_state()
            await context.bot.send_message(
                chat_id=chat_id,
                text=format_prompt_screen_text(),
                parse_mode=ParseMode.HTML,
                reply_markup=prompt_settings_keyboard(),
            )
        elif target == "refs":
            await context.bot.send_message(
                chat_id=chat_id,
                text=format_refs_screen_text(),
                parse_mode=ParseMode.HTML,
                reply_markup=refs_inline_keyboard(),
            )
        return

    # Изменение настроек (maxsplit=2 сохраняет двоеточие внутри "1:1", "9:16" и т.д.)
    if data.startswith("set:"):
        parts = data.split(":", 2)
        if len(parts) < 3:
            await query.answer()
            return
        action, val = parts[1], parts[2]

        if action == "model" and val in IMAGE_MODELS:
            STATE["image_model"] = val
            await save_state()
            await query.answer(f"Модель: {IMAGE_MODELS[val]['label']}")
            await safe_edit(query, format_gen_screen_text(), gen_settings_keyboard())
            return

        if action == "ratio" and val in ASPECT_RATIOS:
            STATE["aspect_ratio"] = val
            await save_state()
            await query.answer(f"Формат: {val}")
            await safe_edit(query, format_gen_screen_text(), gen_settings_keyboard())
            return

        if action == "toggle" and val == "count":
            STATE["count"] = 1 if STATE["count"] == 2 else 2
            await save_state()
            await query.answer(f"Количество: x{STATE['count']} фото")
            await safe_edit(query, format_gen_screen_text(), gen_settings_keyboard())
            return

        if action == "toggle" and val == "png":
            STATE["auto_png"] = not STATE["auto_png"]
            await save_state()
            await query.answer(f"+PNG: {'ВКЛ' if STATE['auto_png'] else 'ВЫКЛ'}")
            await safe_edit(query, format_gen_screen_text(), gen_settings_keyboard())
            return

        if action == "writer" and val in WRITER_MODELS:
            STATE["writer"] = val
            await save_state()
            await query.answer(f"Пишет: {WRITER_MODELS[val]['label']}")
            await safe_edit(query, format_prompt_screen_text(), prompt_settings_keyboard())
            return

        if action == "engine" and val in TARGET_ENGINES:
            STATE["target_engine"] = val
            if val == "nb":
                STATE["prompt_lang"] = "en"
            await save_state()
            await query.answer(f"Под: {TARGET_ENGINES[val]}")
            await safe_edit(query, format_prompt_screen_text(), prompt_settings_keyboard())
            return

        if action == "toggle" and val == "lang":
            STATE["prompt_lang"] = "ru" if STATE["prompt_lang"] == "en" else "en"
            await save_state()
            await query.answer(f"Язык: {STATE['prompt_lang'].upper()}")
            await safe_edit(query, format_prompt_screen_text(), prompt_settings_keyboard())
            return

        if action == "pr_ratio" and val in ASPECT_RATIOS:
            STATE["aspect_ratio"] = val
            await save_state()
            await query.answer(f"Формат: {val}")
            await safe_edit(query, format_prompt_screen_text(), prompt_settings_keyboard())
            return

    # Персонажи
    if data.startswith("ref:"):
        parts = data.split(":", 2)
        sub = parts[1]
        if sub == "tog" and len(parts) == 3:
            rid = parts[2]
            if rid in STATE["refs"]:
                if rid in STATE["selected_refs"]:
                    STATE["selected_refs"].remove(rid)
                else:
                    STATE["selected_refs"].append(rid)
                await save_state()
            await query.answer()
        elif sub == "clear":
            STATE["selected_refs"] = []
            await save_state()
            await query.answer("Выбор снят")

        await safe_edit(query, format_refs_screen_text(), refs_inline_keyboard())
        return

    # Кнопки под результатами генерации
    if data.startswith("gen:"):
        _, sub, item_id = data.split(":", 2)
        if sub == "png":
            imgs = BATCH_CACHE.get(item_id)
            if not imgs:
                await query.answer("Эти фото уже выгружены из кэша памяти.", show_alert=True)
                return
            await query.answer("Отправляю оригиналы PNG...")
            await send_png_documents(chat_id, context, imgs)
            return

        if sub == "again":
            params = GEN_CACHE.get(item_id)
            if not params:
                await query.answer("Параметры прошлой генерации устарели — отправь промпт заново.", show_alert=True)
                return
            await query.answer("Запускаю ещё варианты!")
            await run_image_generation(
                chat_id=chat_id,
                context=context,
                prompt_text=params["prompt"],
                named_refs=params["named_refs"],
                extra_refs=params["extra_refs"],
                force_no_refs=params["force_no_refs"],
            )
            return

    # Кнопки под готовым промптом
    if data.startswith("pr:"):
        _, sub, pid = data.split(":", 2)
        entry = PROMPT_CACHE.get(pid)
        if not entry:
            await query.answer("Этот промпт выгружен из кэша — просто ответь на него (реплаем) с нужной правкой!", show_alert=True)
            return

        if sub == "test":
            named_refs = get_selected_ref_items()
            if not named_refs:
                await query.answer("Сначала отметь персонажа в «👤 Персонажи»!", show_alert=True)
                return
            await query.answer("Запускаю тест на выбранных персонажах!")
            await run_image_generation(
                chat_id=chat_id,
                context=context,
                prompt_text=entry["prompt"],
                named_refs=named_refs,
                extra_refs=[],
            )
            return

        if sub == "scratch":
            await query.answer("Рисую с нуля по этому промпту!")
            await run_image_generation(
                chat_id=chat_id,
                context=context,
                prompt_text=entry["prompt"],
                named_refs=[],
                extra_refs=[],
                force_no_refs=True,
            )
            return

        if sub == "safe":
            await query.answer("Смягчаю формулировки под фильтры...")
            await run_prompt_writing(
                chat_id=chat_id,
                context=context,
                ref_images=entry["ref_images"],
                user_wish=entry["user_wish"],
                writer_key=entry["writer"],
                target_engine=entry["engine"],
                lang=entry["lang"],
                existing_prompt=entry["prompt"],
                soften_filters=True,
            )
            return

        if sub == "rw":
            new_writer = "gpt" if entry["writer"] == "gemini" else "gemini"
            await query.answer(f"Переписываю через {WRITER_MODELS[new_writer]['label']}...")
            await run_prompt_writing(
                chat_id=chat_id,
                context=context,
                ref_images=entry["ref_images"],
                user_wish=entry["user_wish"],
                writer_key=new_writer,
                target_engine=entry["engine"],
                lang=entry["lang"],
            )
            return

        if sub == "eng":
            new_engine = "gpt" if entry["engine"] == "nb" else "nb"
            new_lang = "en" if new_engine == "nb" else STATE["prompt_lang"]
            await query.answer(f"Адаптирую под {TARGET_ENGINES[new_engine]}...")
            await run_prompt_writing(
                chat_id=chat_id,
                context=context,
                ref_images=entry["ref_images"],
                user_wish=entry["user_wish"],
                writer_key=entry["writer"],
                target_engine=new_engine,
                lang=new_lang,
                existing_prompt=entry["prompt"],
            )
            return

    await query.answer()


# =========================
# НАСТРОЙКА СИСТЕМНОГО «≡ МЕНЮ» И ОШИБКИ
# =========================
async def post_init(app: Application) -> None:
    commands = [
        BotCommand("menu", "🏠 Главное меню"),
        BotCommand("gen", "🎨 Режим: Генерация фото"),
        BotCommand("prompt", "✍️ Режим: Промпт по фото"),
        BotCommand("refs", "👤 Персонажи"),
        BotCommand("backup", "📦 Скачать ZIP-бэкап"),
        BotCommand("clear", "🧹 Очистить временные рефы"),
    ]
    await app.bot.set_my_commands(commands)
    await app.bot.set_chat_menu_button(menu_button=MenuButtonCommands())
    logger.info("Bot commands & menu button configured.")


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.exception("Unhandled error: %s", context.error)
    if isinstance(update, Update) and update.effective_chat:
        try:
            await context.bot.send_message(
                chat_id=update.effective_chat.id,
                text=f"⚠️ Внутренняя ошибка: <code>{html.escape(short_err(context.error))}</code>",
                parse_mode=ParseMode.HTML,
            )
        except Exception:
            pass


# =========================
# ТОЧКА ВХОДА
# =========================
def main() -> None:
    if not TELEGRAM_TOKEN or not ROUTMY_API_KEY:
        raise RuntimeError(
            "Задай переменные окружения TELEGRAM_TOKEN и ROUTMY_API_KEY (и ALLOWED_USER_ID) в настройках Bothost."
        )

    load_state()
    logger.info("Loaded state: mode=%s, refs=%d", STATE["mode"], len(STATE["refs"]))

    app = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .concurrent_updates(True)
        .post_init(post_init)
        .build()
    )

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("menu", cmd_menu))
    app.add_handler(CommandHandler("gen", cmd_gen))
    app.add_handler(CommandHandler("prompt", cmd_prompt))
    app.add_handler(CommandHandler("refs", cmd_refs))
    app.add_handler(CommandHandler("addref", cmd_addref_reply))
    app.add_handler(CommandHandler("delref", cmd_delref))
    app.add_handler(CommandHandler("backup", cmd_backup))
    app.add_handler(CommandHandler("clear", cmd_clear))

    app.add_handler(
        MessageHandler(
            filters.Document.FileExtension("zip") | filters.Document.MimeType("application/zip"),
            handle_zip_restore,
        )
    )
    app.add_handler(
        MessageHandler(
            filters.PHOTO | filters.Document.IMAGE,
            handle_photo_or_image_doc,
        )
    )
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_error_handler(error_handler)

    logger.info("PhotoStudio bot started polling...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
