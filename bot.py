import os
import json
import math
import time
import uuid
import shutil
import asyncio
import subprocess
from aiohttp import web
from telethon import TelegramClient, events, Button
from groq import Groq
from google import genai
from google.genai import types

API_ID = int(os.environ["API_ID"])
API_HASH = os.environ["API_HASH"]
BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

FALLBACK_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
WHISPER_MODEL = "whisper-large-v3"
CHUNK_SECONDS = 600  # 10 minutes

bot = TelegramClient("srt_bot_session", API_ID, API_HASH)
ai_client = genai.Client(api_key=GEMINI_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)

pending_jobs = {}
job_lock = asyncio.Lock()

LANG_NAMES = {
    "auto": "Auto-detect",
    "en": "English",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
}


def get_video_duration(file_path: str) -> float:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def split_video_into_chunks(input_path: str, output_dir: str) -> list[str]:
    duration = get_video_duration(input_path)

    if duration < 19.5 * 60:
        single_part = os.path.join(output_dir, "part_001.mp4")
        shutil.copy2(input_path, single_part)
        return [single_part]

    if duration < 29.5 * 60:
        seg_time = math.ceil(duration / 2)
    else:
        seg_time = CHUNK_SECONDS

    pattern = os.path.join(output_dir, "part_%03d.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-c", "copy",
        "-map", "0",
        "-f", "segment",
        "-segment_time", str(seg_time),
        "-reset_timestamps", "1",
        pattern,
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return sorted(
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.startswith("part_") and f.endswith(".mp4")
    )


def extract_audio_for_whisper(video_path: str, audio_path: str):
    cmd = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-b:a", "64k",
        audio_path,
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)


def ms_to_srt_time(ms: int) -> str:
    if ms < 0:
        ms = 0
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def transcribe_with_whisper(audio_path: str, lang_code: str) -> list[dict]:
    with open(audio_path, "rb") as f:
        kwargs = {
            "file": (os.path.basename(audio_path), f.read()),
            "model": WHISPER_MODEL,
            "response_format": "verbose_json",
            "timestamp_granularities": ["segment"],
        }
        if lang_code != "auto":
            kwargs["language"] = lang_code

        transcription = groq_client.audio.transcriptions.create(**kwargs)

    segments = getattr(transcription, "segments", None) or []
    parsed = []
    for idx, seg in enumerate(segments, start=1):
        start_s = seg["start"] if isinstance(seg, dict) else seg.start
        end_s = seg["end"] if isinstance(seg, dict) else seg.end
        text = (seg["text"] if isinstance(seg, dict) else seg.text).strip()
        if not text:
            continue
        parsed.append({
            "id": idx,
            "start_ms": int(round(float(start_s) * 1000)),
            "end_ms": int(round(float(end_s) * 1000)),
            "orig": text,
        })
    return parsed


def translate_segments_with_gemini(video_path: str, segments: list[dict], lang_code: str) -> list[dict]:
    if not segments:
        return []

    lang_label = LANG_NAMES.get(lang_code, "Auto-detect")
    lines_payload = [{"id": s["id"], "text": s["orig"]} for s in segments]

    prompt = f"""
You are a professional Burmese (Myanmar) movie & video subtitle translator.
Watch this video carefully so you understand who is speaking, their gender, tone, relationship, and scene context.

Below are the exact speech-timed subtitle lines transcribed from this video (Source language: {lang_label}):
{json.dumps(lines_payload, ensure_ascii=False)}

Translate every line into natural, accurate, conversational Burmese (Myanmar Unicode) that matches what a native Myanmar speaker would say in that exact scene.
- Do NOT merge or skip any IDs.
- Keep each line concise and readable as a subtitle.
- Return ONLY a JSON object in this exact format:
{{"translations": [{{"id": 1, "mm": "..."}}]}}
"""
    uploaded_file = ai_client.files.upload(file=video_path)
    try:
        while uploaded_file.state.name == "PROCESSING":
            time.sleep(3)
            uploaded_file = ai_client.files.get(name=uploaded_file.name)

        if uploaded_file.state.name != "ACTIVE":
            raise RuntimeError(f"Gemini file processing failed: {uploaded_file.state.name}")

        last_err = None
        data = None
        for model_name in FALLBACK_MODELS:
            for _ in range(2):
                try:
                    response = ai_client.models.generate_content(
                        model=model_name,
                        contents=[uploaded_file, prompt],
                        config=types.GenerateContentConfig(
                            temperature=0.2,
                            response_mime_type="application/json",
                        ),
                    )
                    data = json.loads(response.text)
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(4)
            if data is not None:
                break

        if data is None:
            raise last_err

        mm_map = {item["id"]: item["mm"].strip() for item in data.get("translations", []) if "id" in item and "mm" in item}
    finally:
        try:
            ai_client.files.delete(name=uploaded_file.name)
        except Exception:
            pass

    for seg in segments:
        seg["mm"] = mm_map.get(seg["id"], seg["orig"])
    return segments


def build_srt_from_segments(segments: list[dict], offset_ms: int = 0, use_key: str = "mm") -> str:
    entries = []
    for idx, seg in enumerate(segments, start=1):
        start = ms_to_srt_time(seg["start_ms"] + offset_ms)
        end = ms_to_srt_time(seg["end_ms"] + offset_ms)
        text = seg.get(use_key) or seg["orig"]
        entries.append(f"{idx}\n{start} --> {end}\n{text}")
    return "\n\n".join(entries) + "\n"


def merge_all_segments_to_srt(part_results: list[tuple[list[dict], float]]) -> str:
    entries = []
    counter = 1
    offset_ms = 0

    for segments, chunk_duration in part_results:
        for seg in segments:
            start = ms_to_srt_time(seg["start_ms"] + offset_ms)
            end = ms_to_srt_time(seg["end_ms"] + offset_ms)
            text = seg.get("mm") or seg["orig"]
            entries.append(f"{counter}\n{start} --> {end}\n{text}")
            counter += 1
        offset_ms += int(round(chunk_duration * 1000))

    return "\n\n".join(entries) + "\n"


@bot.on(events.NewMessage(pattern=r"^/start$"))
async def cmd_start(event):
    await event.reply(
        "Video တစ်ခု ပို့ပေးပါ။\n"
        "1. Whisper AI ဖြင့် အသံစ/အသံရပ် Timing အတိအကျ ဖမ်းပေးပါမယ်။\n"
        "2. Gemini AI ဖြင့် Video ကို ကြည့်ပြီး မြန်မာလို သဘာဝကျကျ ဘာသာပြန်ပေးပါမယ်။"
    )


@bot.on(events.NewMessage(incoming=True))
async def handle_video(event):
    if not event.is_private:
        return
    if not event.video and not (event.document and event.document.mime_type and event.document.mime_type.startswith("video/")):
        return

    job_id = uuid.uuid4().hex[:8]
    pending_jobs[job_id] = {"message": event.message, "chat_id": event.chat_id}

    buttons = [
        [Button.inline("Auto -> MM", data=f"lang:{job_id}:auto"), Button.inline("English -> MM", data=f"lang:{job_id}:en")],
        [Button.inline("Japanese -> MM", data=f"lang:{job_id}:ja"), Button.inline("Chinese -> MM", data=f"lang:{job_id}:zh")],
        [Button.inline("Korean -> MM", data=f"lang:{job_id}:ko")],
    ]
    await event.reply("ဘယ်ဘာသာစကားကနေ မြန်မာလို ပြန်ပေးရမလဲ?", buttons=buttons)


@bot.on(events.CallbackQuery(pattern=rb"^lang:([^:]+):([^:]+)$"))
async def handle_lang_choice(event):
    job_id = event.pattern_match.group(1).decode()
    lang_code = event.pattern_match.group(2).decode()

    if job_id not in pending_jobs:
        await event.answer("Job သက်တမ်းကုန်သွားပါပြီ။ Video ပြန်ပို့ပေးပါ။", alert=True)
        return

    pending_jobs[job_id]["lang"] = lang_code
    buttons = [
        [Button.inline("SRT ဖိုင်သီးသန့် (Parts + Full SRT)", data=f"mode:{job_id}:srt")],
        [Button.inline("Video အပိုင်းများ + SRT ဖိုင်များ", data=f"mode:{job_id}:both")],
    ]
    await event.edit(f"ဘာသာစကား: {LANG_NAMES.get(lang_code)}\n\nဘယ်ပုံစံနဲ့ ထုတ်ယူမလဲ?", buttons=buttons)


@bot.on(events.CallbackQuery(pattern=rb"^mode:([^:]+):([^:]+)$"))
async def handle_mode_choice(event):
    job_id = event.pattern_match.group(1).decode()
    mode = event.pattern_match.group(2).decode()

    job = pending_jobs.pop(job_id, None)
    if not job:
        await event.answer("Job သက်တမ်းကုန်သွားပါပြီ။ Video ပြန်ပို့ပေးပါ။", alert=True)
        return

    if job_lock.locked():
        await event.edit("လက်ရှိ တခြား Video တစ်ခု စစ်ဆေးနေပါတယ်—ပြီးတာနဲ့ သင့်အလှည့် ဆက်လုပ်ပေးပါမယ် (ခဏစောင့်ပေးပါ)။")

    async with job_lock:
        await event.edit("Video ကို ဒေါင်းလုဒ်ဆွဲပြီး ပြင်ဆင်နေပါတယ်... ခဏစောင့်ပေးပါ။")

        work_dir = os.path.join("/tmp", f"srt_{job_id}")
        os.makedirs(work_dir, exist_ok=True)
        input_path = os.path.join(work_dir, "input.mp4")

        try:
            await bot.download_media(job["message"], file=input_path)
            parts = await asyncio.to_thread(split_video_into_chunks, input_path, work_dir)
            total_parts = len(parts)

            await event.edit(f"စုစုပေါင်း {total_parts} ပိုင်း ရပါတယ်။ Whisper Timing + Gemini Translation စတင်နေပါပြီ...")

            part_results = []
            for idx, part_path in enumerate(parts, start=1):
                await bot.send_message(job["chat_id"], f"Part {idx}/{total_parts}: အသံ Timing ဖမ်းပြီး ဘာသာပြန်နေပါတယ်...")

                audio_path = os.path.join(work_dir, f"part_{idx:03d}.mp3")
                await asyncio.to_thread(extract_audio_for_whisper, part_path, audio_path)

                segments = await asyncio.to_thread(transcribe_with_whisper, audio_path, job["lang"])
                segments = await asyncio.to_thread(translate_segments_with_gemini, part_path, segments, job["lang"])

                part_duration = await asyncio.to_thread(get_video_duration, part_path)
                part_results.append((segments, part_duration))

                srt_text = build_srt_from_segments(segments, use_key="mm")
                srt_path = os.path.join(work_dir, f"part_{idx:03d}_mm.srt")
                with open(srt_path, "w", encoding="utf-8") as f:
                    f.write(srt_text)

                if mode == "both":
                    await bot.send_file(job["chat_id"], part_path, caption=f"Video Part {idx}/{total_parts}")
                await bot.send_file(job["chat_id"], srt_path, caption=f"Subtitle Part {idx}/{total_parts}")

            if total_parts > 1:
                full_srt = merge_all_segments_to_srt(part_results)
                full_srt_path = os.path.join(work_dir, "full_subtitle_mm.srt")
                with open(full_srt_path, "w", encoding="utf-8") as f:
                    f.write(full_srt)
                await bot.send_file(job["chat_id"], full_srt_path, caption="Full Movie Subtitle (အစအဆုံး ပေါင်းထားသော SRT)")

            await bot.send_message(job["chat_id"], "အားလုံး ပြီးစီးပါပြီ!")
        except Exception as e:
            await bot.send_message(job["chat_id"], f"Error တက်သွားပါတယ်: {e}")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", lambda request: web.Response(text="Subtitle SRT Bot (Whisper + Gemini Fallback) is running!"))
    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.environ.get("PORT", 10000))
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()


async def main():
    await start_web_server()
    await bot.start(bot_token=BOT_TOKEN)
    print("Subtitle SRT Bot စတင်အလုပ်လုပ်နေပါပြီ...")
    await bot.run_until_disconnected()


if __name__ == "__main__":
    asyncio.run(main())
