import os
import re
import math
import time
import uuid
import shutil
import asyncio
import subprocess
from aiohttp import web
from telethon import TelegramClient, events, Button
from google import genai
from google.genai import types

API_ID = int(os.environ["API_ID"])
API_HASH = os.environ["API_HASH"]
BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

MODEL_ID = "gemini-3.5-flash-lite"
CHUNK_SECONDS = 600  # 10 minutes

bot = TelegramClient("srt_bot_session", API_ID, API_HASH)
ai_client = genai.Client(api_key=GEMINI_API_KEY)

pending_jobs = {}
job_lock = asyncio.Lock()  # တစ်ကြိမ်လျှင် Video ၁ ခုသာ စစ်ဆေးရန်

LANG_NAMES = {
    "auto": "Auto-detect (English, Japanese, Chinese, Korean, etc.)",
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

    # ၁၉.၅ မိနစ်အောက် (ဥပမာ - 12 min, 15 min) ဆိုရင် မဖြတ်ပါ
    if duration < 19.5 * 60:
        single_part = os.path.join(output_dir, "part_001.mp4")
        shutil.copy2(input_path, single_part)
        return [single_part]

    # ၂၀ မိနစ်ဝန်းကျင်မှ ၂၉.၅ မိနစ်အောက်ဆိုရင် ၂ ပိုင်းအတိ ဖြတ်ပါ
    if duration < 29.5 * 60:
        seg_time = math.ceil(duration / 2)
    else:
        # မိနစ် ၃၀ နှင့်အထက် (1/2/3 နာရီ) ဆိုရင် ၁၀ မိနစ်စီ ဖြတ်ပါ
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
    parts = sorted(
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.startswith("part_") and f.endswith(".mp4")
    )
    return parts


def clean_srt_text(raw_text: str) -> str:
    text = raw_text.strip()
    text = re.sub(r"^```(?:srt)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def srt_time_to_ms(t: str) -> int:
    h, m, s_ms = t.strip().split(":")
    s, ms = s_ms.split(",")
    return (int(h) * 3600 + int(m) * 60 + int(s)) * 1000 + int(ms)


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


def shift_and_merge_srt(srt_blocks: list[tuple[str, float]]) -> str:
    merged_entries = []
    counter = 1
    offset_ms = 0

    for srt_content, chunk_duration in srt_blocks:
        blocks = re.split(r"\n\s*\n", srt_content.strip())
        for block in blocks:
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if len(lines) < 3:
                continue
            time_line_idx = 1 if "-->" in lines[1] else (0 if "-->" in lines[0] else -1)
            if time_line_idx == -1:
                continue

            time_match = re.match(
                r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})",
                lines[time_line_idx],
            )
            if not time_match:
                continue

            start_ms = srt_time_to_ms(time_match.group(1)) + offset_ms
            end_ms = srt_time_to_ms(time_match.group(2)) + offset_ms
            text_lines = lines[time_line_idx + 1 :]
            if not text_lines:
                continue

            merged_entries.append(
                f"{counter}\n{ms_to_srt_time(start_ms)} --> {ms_to_srt_time(end_ms)}\n" + "\n".join(text_lines)
            )
            counter += 1

        offset_ms += int(round(chunk_duration * 1000))

    return "\n\n".join(merged_entries) + "\n"


def generate_srt_for_chunk(video_path: str, lang_code: str) -> str:
    lang_label = LANG_NAMES.get(lang_code, "Auto-detect")
    prompt = f"""
Watch this video and listen to the audio carefully.
Source language: {lang_label}.
Target language: Natural, conversational Burmese (Myanmar Unicode).

Task:
1. Transcribe and translate all spoken dialogue (and important on-screen text if relevant) into natural Burmese.
2. Pay close attention to visual context (who is speaking, tone, gender, formality) so pronouns and phrasing match the scene accurately.
3. Align timestamps accurately to the audio in this video clip (starting from 00:00:00,000).
4. Output ONLY valid .srt subtitle format. Do NOT include markdown code fences (```), explanations, or extra text.
"""
    uploaded_file = ai_client.files.upload(file=video_path)
    try:
        while uploaded_file.state.name == "PROCESSING":
            time.sleep(3)
            uploaded_file = ai_client.files.get(name=uploaded_file.name)

        if uploaded_file.state.name != "ACTIVE":
            raise RuntimeError(f"Gemini file processing failed: {uploaded_file.state.name}")

        response = ai_client.models.generate_content(
            model=MODEL_ID,
            contents=[uploaded_file, prompt],
            config=types.GenerateContentConfig(temperature=0.3),
        )
        return clean_srt_text(response.text or "")
    finally:
        try:
            ai_client.files.delete(name=uploaded_file.name)
        except Exception:
            pass


@bot.on(events.NewMessage(pattern=r"^/start$"))
async def cmd_start(event):
    await event.reply(
        "Video တစ်ခု ပို့ပေးပါ။\n"
        "- မိနစ် ၂၀ အောက် Video တွေကို မဖြတ်ဘဲ တစ်ပိုင်းတည်း စစ်ပေးပါမယ်။\n"
        "- မိနစ် ၂၀ ဝန်းကျင်ဆိုရင် ၂ ပိုင်း ဖြတ်ပေးပါမယ်။\n"
        "- မိနစ် ၃၀ နှင့်အထက် (1/2/3 နာရီ) ဆိုရင် ၁၀ မိနစ်စီ ဖြတ်စစ်ပြီး ကိုက်ညီတဲ့ မြန်မာစာတန်းထိုး (.srt) ထုတ်ပေးပါမယ်။"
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
        await event.edit("Video ကို ဒေါင်းလုဒ်ဆွဲပြီး စစ်ဆေးနေပါတယ်... ခဏစောင့်ပေးပါ။")

        work_dir = os.path.join("/tmp", f"srt_{job_id}")
        os.makedirs(work_dir, exist_ok=True)
        input_path = os.path.join(work_dir, "input.mp4")

        try:
            await bot.download_media(job["message"], file=input_path)
            parts = await asyncio.to_thread(split_video_into_chunks, input_path, work_dir)
            total_parts = len(parts)

            await event.edit(f"စုစုပေါင်း {total_parts} ပိုင်း ရပါတယ်။ Gemini AI နဲ့ စတင်စစ်ဆေးနေပါပြီ...")

            srt_blocks = []
            for idx, part_path in enumerate(parts, start=1):
                await bot.send_message(job["chat_id"], f"Part {idx}/{total_parts} ကို စစ်ဆေးနေပါတယ်...")

                srt_text = await asyncio.to_thread(generate_srt_for_chunk, part_path, job["lang"])
                part_duration = await asyncio.to_thread(get_video_duration, part_path)
                srt_blocks.append((srt_text, part_duration))

                srt_path = os.path.join(work_dir, f"part_{idx:03d}_mm.srt")
                with open(srt_path, "w", encoding="utf-8") as f:
                    f.write(srt_text)

                if mode == "both":
                    await bot.send_file(job["chat_id"], part_path, caption=f"Video Part {idx}/{total_parts}")
                await bot.send_file(job["chat_id"], srt_path, caption=f"Subtitle Part {idx}/{total_parts}")

            if total_parts > 1:
                full_srt = shift_and_merge_srt(srt_blocks)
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
    app.router.add_get("/", lambda request: web.Response(text="Subtitle SRT Bot is running!"))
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
