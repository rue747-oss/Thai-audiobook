import streamlit as st
import asyncio
import base64
import io
import json
import os
import re
import tempfile
import time
import zipfile
import numpy as np
from scipy.signal import butter, lfilter
import fitz  # PyMuPDF
from docx import Document
from pydantic import BaseModel
from google import genai
from google.genai import types
from google.genai.errors import APIError
from openai import OpenAI
import edge_tts
from edge_tts.exceptions import IncompleteAudio, NoAudioReceived
from pydub import AudioSegment

# --- ตั้งค่าหน้าเว็บ ---
st.set_page_config(page_title="AI Thai Audiobook Pro", page_icon="📚", layout="centered")

# --- ระบบล็อกอินด้วย APP_PASSWORD ---
def check_password():
    app_pwd = st.secrets.get("APP_PASSWORD", "")
    if not app_pwd:
        return True
    if st.session_state.get("authenticated", False):
        return True
    st.title("🔒 กรุณาเข้าสู่ระบบ")
    st.caption("แอปพลิเคชันนี้จำกัดสิทธิ์การใช้งาน กรุณากรอกรหัสผ่านเพื่อเข้าใช้งาน")
    with st.form("login_form"):
        pwd_input = st.text_input("รหัสผ่าน (APP_PASSWORD)", type="password")
        submitted = st.form_submit_button("เข้าสู่ระบบ", type="primary")
        if submitted:
            if pwd_input == app_pwd:
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("❌ รหัสผ่านไม่ถูกต้อง กรุณาลองใหม่อีกครั้ง")
    return False

if not check_password():
    st.stop()

st.title("📚 อ่านนิยายแยกเสียงตัวละคร (ฉบับสมบูรณ์ v2)")

# --- เก็บข้อมูลชั่วคราวใน Session State ---
if "preview_audios" not in st.session_state:
    st.session_state.preview_audios = {}
if "ocr_cache" not in st.session_state:
    st.session_state.ocr_cache = {}
if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = None
if "analyzed_script" not in st.session_state:
    st.session_state.analyzed_script = None
if "analyzed_section_key" not in st.session_state:
    st.session_state.analyzed_section_key = None

# --- โครงสร้างข้อมูลสำหรับให้ AI ตอบกลับ ---
class DialogueLine(BaseModel):
    character: str
    voice_type: str
    text: str

class Script(BaseModel):
    lines: list[DialogueLine]

# --- ฟังก์ชันแปลงข้อความช่วงตัวเลข ---
def parse_page_ranges(range_str, max_items):
    range_str = range_str.strip().lower()
    if range_str in ["all", "ทั้งหมด", "*"]:
        return list(range(max_items))
    indices = set()
    parts = range_str.split(',')
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            bounds = part.split('-')
            if len(bounds) == 2 and bounds[0].strip().isdigit() and bounds[1].strip().isdigit():
                start = max(1, int(bounds[0].strip()))
                end = min(max_items, int(bounds[1].strip()))
                if start <= end:
                    for i in range(start - 1, end):
                        indices.add(i)
        elif part.isdigit():
            idx = int(part) - 1
            if 0 <= idx < max_items:
                indices.add(idx)
    return sorted(list(indices))

# --- ฟังก์ชันประมวลผลน้ำเสียง ---
def apply_voice_texture(segment, texture):
    if texture == "ปกติ (Normal)":
        return segment
    elif texture == "เสียงทุ้ม (Deep)":
        filtered = segment.low_pass_filter(2200)
        return filtered + 2.5
    elif texture == "เสียงแหลม (Sharp)":
        filtered = segment.high_pass_filter(320)
        return filtered + 1.5
    elif texture == "เสียงใส (Clear)":
        filtered = segment.high_pass_filter(180).low_pass_filter(7500)
        return filtered + 2.0
    elif texture == "เสียงแหบ (Raspy)":
        mono = segment.set_channels(1)
        samples = np.array(mono.get_array_of_samples(), dtype=np.float32)
        if len(samples) == 0:
            return segment
        max_val = np.max(np.abs(samples)) or 1.0
        norm_samples = samples / max_val
        sr = mono.frame_rate
        nyq = 0.5 * sr
        low = min(800 / nyq, 0.99)
        high = min(3500 / nyq, 0.99)
        b, a = butter(2, [low, high], btype='band')
        noise = np.random.normal(0, 1, len(norm_samples))
        breath_noise = lfilter(b, a, noise)
        envelope = np.abs(norm_samples)
        raspy_signal = (norm_samples * 0.88) + (breath_noise * envelope * 0.35)
        raspy_signal = np.clip(raspy_signal * max_val, -32768, 32767).astype(np.int16)
        raspy_seg = AudioSegment(
            raspy_signal.tobytes(), frame_rate=sr, sample_width=2, channels=1
        )
        return raspy_seg.low_pass_filter(3800) + 1.5
    return segment

# --- ฟังก์ชันคำนวณค่า Rate/Pitch เสริม ---
def get_adjusted_tts_params(rate, pitch, texture):
    adj_rate = rate
    adj_pitch = pitch
    if texture == "เสียงทุ้ม (Deep)":
        adj_pitch = max(-50, pitch - 10)
        adj_rate = max(-50, rate - 3)
    elif texture == "เสียงแหลม (Sharp)":
        adj_pitch = min(50, pitch + 15)
    elif texture == "เสียงแหบ (Raspy)":
        adj_pitch = max(-50, pitch - 6)
        adj_rate = max(-50, rate - 5)
    elif texture == "เสียงใส (Clear)":
        adj_pitch = min(50, pitch + 4)
        adj_rate = min(50, rate + 3)
    return f"{adj_rate:+d}%", f"{adj_pitch:+d}Hz"

# --- ฟังก์ชันเรียก Typhoon OCR อ่านภาพ ---
def run_typhoon_ocr(typhoon_key, image_bytes):
    client = OpenAI(api_key=typhoon_key, base_url="https://opentyphoon.ai")
    b64_img = base64.b64encode(image_bytes).decode("utf-8")
    prompt = (
        "You are a precise Thai OCR engine. Transcribe ALL text visible in this document image "
        "from the very top line down to the very bottom line of the page. "
        "Do NOT summarize, skip, or truncate any paragraphs, footnotes, or bottom lines. "
        "Read column by column in natural reading order. "
        "Output only the complete plain text without markdown symbols or explanations."
    )
    response = client.chat.completions.create(
        model="typhoon-ocr",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        ],
        max_tokens=8192,
        temperature=0.0,
    )
    raw_md = response.choices[0].message.content or ""
    clean_text = re.sub(r'(^|\n)#+\s*', r'\1', raw_md)
    clean_text = clean_text.replace('**', '').replace('__', '').strip()
    return clean_text

# --- ฟังก์ชันตัดแบ่งข้อความสำหรับ TXT / DOCX ---
def split_text_into_chapters(full_text, max_chars=3000):
    pattern = r'(?=\n\s*(?:บทที่|ตอนที่|Chapter|CHAPTER)\s*\d+)'
    parts = [p.strip() for p in re.split(pattern, full_text) if p.strip()]
    if len(parts) > 1:
        chapters = {}
        for i, part in enumerate(parts):
            first_line = part.split('\n')[0][:40].strip()
            chapters[f"ตอนที่ {i+1}: {first_line}"] = {"type": "text", "content": part}
        return chapters
    lines = full_text.split('\n')
    chapters = {}
    current_chunk = []
    current_len = 0
    part_num = 1
    for line in lines:
        if current_len + len(line) > max_chars and current_chunk:
            chapters[f"ช่วงที่ {part_num} (ประมาณ {current_len:,} ตัวอักษร)"] = {
                "type": "text",
                "content": "\n".join(current_chunk),
            }
            current_chunk = [line]
            current_len = len(line)
            part_num += 1
        else:
            current_chunk.append(line)
            current_len += len(line) + 1
    if current_chunk:
        chapters[f"ช่วงที่ {part_num} (ประมาณ {current_len:,} ตัวอักษร)"] = {
            "type": "text",
            "content": "\n".join(current_chunk),
        }
    return chapters

# --- ฟังก์ชันดึงข้อมูลจากไฟล์ ---
def extract_sections(uploaded_file):
    ext = uploaded_file.name.split('.')[-1].lower()
    sections = {}
    file_bytes = uploaded_file.getvalue()
    if ext == "pdf":
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            total_pages = len(doc)
            for i, page in enumerate(doc):
                page_text = page.get_text().strip()
                if len(page_text) > 15:
                    sections[f"หน้า {i+1} / {total_pages}"] = {"type": "text", "content": page_text}
                else:
                    sections[f"หน้า {i+1} / {total_pages} 🖼️ (ภาพสแกน)"] = {
                        "type": "scanned_pdf",
                        "page_index": i,
                        "pdf_bytes": file_bytes,
                    }
    elif ext == "txt":
        full_text = file_bytes.decode("utf-8").strip()
        sections = split_text_into_chapters(full_text)
    elif ext in ["docx", "doc"]:
        doc = Document(uploaded_file)
        full_text = "\n".join([p.text for p in doc.paragraphs]).strip()
        sections = split_text_into_chapters(full_text)
    return sections

# --- ฟังก์ชันใช้ Gemini แยกตัวละครและช่วงวัย ---
def parse_script_with_gemini(api_key, raw_text):
    client = genai.Client(api_key=api_key)
    prompt = (
        "วิเคราะห์ข้อความภาษาไทยต่อไปนี้ และแยกเป็นบทบรรยายและบทพูดของตัวละครตามลำดับทีละวรรคหรือทีละประโยค\n"
        "ระบุชื่อตัวละครในช่อง character (หากเป็นบทบรรยายให้ใส่ว่า 'ผู้บรรยาย')\n"
        "และเลือก voice_type ที่ตรงกับเพศและช่วงวัยของตัวละครมากที่สุดจาก 6 ตัวเลือกนี้เท่านั้น:\n"
        "- 'narrator' : บทบรรยายทั่วไป\n"
        "- 'male_adult' : ตัวละครผู้ชาย (วัยรุ่นหรือผู้ใหญ่)\n"
        "- 'female_adult' : ตัวละครผู้หญิง (วัยรุ่นหรือผู้ใหญ่)\n"
        "- 'child' : ตัวละครเด็ก (ทั้งเด็กชายและเด็กหญิง)\n"
        "- 'elder_male' : ตัวละครชายสูงอายุ (คุณตา คุณปู่ ลุงแก่)\n"
        "- 'elder_female' : ตัวละครหญิงสูงอายุ (คุณยาย คุณย่า ป้าแก่)\n\n"
        f"ข้อความ:\n{raw_text}"
    )
    models = ["gemini-2.5-flash", "gemini-2.0-flash"]
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=Script,
        temperature=0.2,
    )
    for model_name in models:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                return json.loads(response.text)["lines"]
            except json.JSONDecodeError as e:
                if attempt < 2:
                    time.sleep(1)
                    continue
                raise RuntimeError("AI ส่งข้อมูล JSON ไม่สมบูรณ์ (ข้อความอาจยาวเกินไป กรุณาลองแบ่งข้อความให้สั้นลง)") from e
            except APIError as e:
                if e.code in (503, 429) and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                elif e.code in (503, 429):
                    break
                else:
                    raise e
    raise RuntimeError("เซิร์ฟเวอร์ Gemini มีผู้ใช้งานหนาแน่นชั่วคราว กรุณารอ 10-20 วินาทีแล้วกดลองใหม่ครับ")

# --- ฟังก์ชันช่วยสังเคราะห์เสียง 1 ประโยค พร้อม Retry ---
async def synthesize_with_retry(text, voice_name, rate_str, pitch_str, output_file, attempts=3):
    fallback_voice = "th-TH-NiwatNeural" if voice_name == "th-TH-PremwadeeNeural" else "th-TH-PremwadeeNeural"
    for attempt in range(1, attempts + 1):
        current_voice = voice_name if attempt < attempts else fallback_voice
        try:
            communicate = edge_tts.Communicate(
                text=text,
                voice=current_voice,
                rate=rate_str,
                pitch=pitch_str,
            )
            await communicate.save(output_file)
            await asyncio.sleep(0.4)
            return
        except (IncompleteAudio, NoAudioReceived) as e:
            if attempt == attempts:
                raise e
            await asyncio.sleep(2 ** attempt)

# --- ฟังก์ชันสร้างเสียงสั้นๆ สำหรับปุ่ม Preview ---
async def generate_preview_bytes(text, voice_name, rate, pitch, texture):
    rate_str, pitch_str = get_adjusted_tts_params(rate, pitch, texture)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        raw_path = tmp.name
    out_path = raw_path.replace(".mp3", "_fx.mp3")
    try:
        await synthesize_with_retry(text, voice_name, rate_str, pitch_str, raw_path)
        seg = AudioSegment.from_mp3(raw_path)
        processed = apply_voice_texture(seg, texture)
        processed.export(out_path, format="mp3")
        with open(out_path, "rb") as f:
            return f.read()
    finally:
        for p in [raw_path, out_path]:
            if os.path.exists(p):
                os.remove(p)

# --- ฟังก์ชันสร้างเสียง 1 ตอน คืนค่าเป็น AudioSegment ---
async def synthesize_chapter_segment(lines, voice_profiles, progress_bar=None):
    combined_audio = AudioSegment.empty()
    with tempfile.TemporaryDirectory() as temp_dir:
        for idx, line in enumerate(lines):
            v_type = line.get("voice_type", "narrator")
            profile = voice_profiles.get(v_type, voice_profiles["narrator"])
            voice_name = profile["voice"]
            texture = profile.get("texture", "ปกติ (Normal)")
            rate_str, pitch_str = get_adjusted_tts_params(profile["rate"], profile["pitch"], texture)
            text = line.get("text", "").strip()
            if text:
                temp_file = os.path.join(temp_dir, f"part_{idx}.mp3")
                await synthesize_with_retry(text, voice_name, rate_str, pitch_str, temp_file)
                segment = AudioSegment.from_mp3(temp_file)
                segment = apply_voice_texture(segment, texture)
                combined_audio += segment + AudioSegment.silent(duration=300)
            if progress_bar:
                progress_bar.progress((idx + 1) / len(lines))
    return combined_audio

# --- ฟังก์ชันแปลง AudioSegment เป็น MP3 Bytes ---
def segment_to_mp3_bytes(audio_segment):
    buf = io.BytesIO()
    audio_segment.export(buf, format="mp3")
    return buf.getvalue()

# --- ส่วนจัดการ API Keys ---
gemini_key = st.secrets.get("GEMINI_API_KEY", "")
typhoon_key = st.secrets.get("TYPHOON_API_KEY", "")
if not gemini_key or not typhoon_key:
    with st.expander("🔑 ตั้งค่า API Keys", expanded=True):
        if not gemini_key:
            gemini_key = st.text_input("Gemini API Key (จำเป็นต้องใช้)", type="password")
        if not typhoon_key:
            typhoon_key = st.text_input("Typhoon API Key (สำหรับอ่าน PDF ภาพสแกน)", type="password")

# --- ส่วนปรับแต่งโทนเสียงและน้ำเสียงตัวละคร ---
TEXTURE_OPTIONS = [
    "ปกติ (Normal)",
    "เสียงทุ้ม (Deep)",
    "เสียงแหลม (Sharp)",
    "เสียงแหบ (Raspy)",
    "เสียงใส (Clear)",
]
default_profiles = {
    "narrator": {
        "label": "📖 ผู้บรรยาย",
        "voice": "th-TH-PremwadeeNeural",
        "texture": "เสียงใส (Clear)",
        "rate": 0,
        "pitch": 0,
        "sample": "กาลครั้งหนึ่งนานมาแล้ว ณ หมู่บ้านเล็กๆ กลางหุบเขาอันเงียบสงบ",
    },
    "male_adult": {
        "label": "👨 ชาย (ผู้ใหญ่)",
        "voice": "th-TH-NiwatNeural",
        "texture": "เสียงทุ้ม (Deep)",
        "rate": 0,
        "pitch": 0,
        "sample": "ไม่ต้องห่วงครับ เดี๋ยวเรื่องนี้ผมจัดการให้เรียบร้อยเอง",
    },
    "female_adult": {
        "label": "👩 หญิง (ผู้ใหญ่)",
        "voice": "th-TH-PremwadeeNeural",
        "texture": "เสียงใส (Clear)",
        "rate": 5,
        "pitch": 5,
        "sample": "ขอบคุณมากเลยนะคะ ฉันดีใจจริงๆ ที่ได้พบคุณที่นี่",
    },
    "child": {
        "label": "🧒 เด็ก",
        "voice": "th-TH-PremwadeeNeural",
        "texture": "เสียงแหลม (Sharp)",
        "rate": 10,
        "pitch": 25,
        "sample": "สวัสดีฮะ วันนี้เราจะไปเที่ยวสวนสนุกกันใช่ไหมครับ",
    },
    "elder_male": {
        "label": "👴 ชายสูงอายุ",
        "voice": "th-TH-NiwatNeural",
        "texture": "เสียงแหบ (Raspy)",
        "rate": -15,
        "pitch": -12,
        "sample": "เอ้า... ค่อยๆ เดินนะลูก ทางข้างหน้ามันลื่น เดี๋ยวจะหกล้มเอา",
    },
    "elder_female": {
        "label": "👵 หญิงสูงอายุ",
        "voice": "th-TH-PremwadeeNeural",
        "texture": "เสียงแหบ (Raspy)",
        "rate": -15,
        "pitch": -8,
        "sample": "ยายทำขนมเตรียมไว้ให้หลานเยอะแยะเลย กินให้อิ่มนะลูก",
    },
}
VOICE_CODE_TO_THAI = {k: v["label"] for k, v in default_profiles.items()}
THAI_TO_VOICE_CODE = {v["label"]: k for k, v in default_profiles.items()}
custom_profiles = {}

with st.expander("🎛️ ปรับแต่งบุคลิกเสียง (ทุ้ม / แหลม / แหบ / ใส) และกดฟังตัวอย่าง", expanded=False):
    st.caption("เลือกน้ำเสียง (Texture) ปรับความเร็ว/ระดับเสียง แล้วกดปุ่ม '🔊 ฟังตัวอย่าง' เพื่อทดสอบบุคลิกตัวละคร")
    for key, cfg in default_profiles.items():
        col_title, col_btn = st.columns([3, 1.2])
        with col_title:
            st.markdown(f"**{cfg['label']}**")
        with col_btn:
            preview_clicked = st.button("🔊 ฟังตัวอย่าง", key=f"btn_{key}", use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            v = st.selectbox(
                "เสียงพื้นฐาน",
                ["th-TH-PremwadeeNeural", "th-TH-NiwatNeural"],
                index=0 if cfg["voice"] == "th-TH-PremwadeeNeural" else 1,
                key=f"v_{key}",
            )
        with c2:
            tex = st.selectbox(
                "บุคลิกน้ำเสียง",
                TEXTURE_OPTIONS,
                index=TEXTURE_OPTIONS.index(cfg["texture"]),
                key=f"tex_{key}",
            )
        c3, c4 = st.columns(2)
        with c3:
            r = st.slider("ความเร็ว (%)", -50, 50, cfg["rate"], key=f"r_{key}")
        with c4:
            p = st.slider("ระดับเสียงพื้นฐาน (Hz)", -50, 50, cfg["pitch"], key=f"p_{key}")
        custom_profiles[key] = {"voice": v, "texture": tex, "rate": r, "pitch": p}
        if preview_clicked:
            with st.spinner("กำลังสังเคราะห์น้ำเสียงตัวอย่าง..."):
                try:
                    audio_data = asyncio.run(generate_preview_bytes(cfg["sample"], v, r, p, tex))
                    st.session_state.preview_audios[key] = audio_data
                except Exception as e:
                    st.error(f"ไม่สามารถสร้างเสียงตัวอย่างได้ชั่วคราว: {e}")
        if key in st.session_state.preview_audios:
            st.audio(st.session_state.preview_audios[key], format="audio/mp3")

st.divider()

# --- ส่วนอัปโหลดไฟล์ ---
uploaded_file = st.file_uploader("📂 อัปโหลดไฟล์นิยาย/บทความ (.pdf, .docx, .txt)")
if uploaded_file:
    if st.session_state.last_uploaded_file != uploaded_file.name:
        st.session_state.ocr_cache = {}
        st.session_state.analyzed_script = None
        st.session_state.analyzed_section_key = None
        st.session_state.last_uploaded_file = uploaded_file.name

    sections = extract_sections(uploaded_file)
    if not sections:
        st.warning("ไม่พบเนื้อหาในไฟล์ครับ")
    else:
        st.success(f"พบเนื้อหาทั้งหมด **{len(sections)}** หน้า/ตอน")
        section_keys = list(sections.keys())
        tab_single, tab_batch = st.tabs(
            ["📖 อ่านทีละหน้า/ตอน (ดูผลวิเคราะห์รายวรรค)", "📦 สร้างรวดเดียวหลายหน้า (รวม MP3 หรือ ZIP)"]
        )

        with tab_single:
            selected_section = st.selectbox("📑 เลือกหน้า หรือ ตอนที่ต้องการอ่าน:", section_keys)
            sec_data = sections[selected_section]
            current_text = ""

            if sec_data["type"] == "scanned_pdf":
                page_idx = sec_data["page_index"]
                with fitz.open(stream=sec_data["pdf_bytes"], filetype="pdf") as doc:
                    with st.expander("👁️ ดูภาพต้นฉบับของหน้านี้", expanded=False):
                        st.image(doc[page_idx].get_pixmap(dpi=150).tobytes("png"), use_container_width=True)
                    if page_idx in st.session_state.ocr_cache:
                        current_text = st.session_state.ocr_cache[page_idx]
                        if st.button("🔄 อ่าน OCR หน้านี้อีกครั้ง", key=f"re_ocr_{page_idx}"):
                            if not typhoon_key:
                                st.error("กรุณาใส่ Typhoon API Key ก่อนใช้งาน OCR ครับ")
                            else:
                                with st.spinner("🌪️ Typhoon OCR กำลังสแกนภาพใหม่ด้วยความละเอียด 250 DPI..."):
                                    try:
                                        high_res_img = doc[page_idx].get_pixmap(dpi=250).tobytes("png")
                                        extracted = run_typhoon_ocr(typhoon_key, high_res_img)
                                        if extracted.strip():
                                            st.session_state.ocr_cache[page_idx] = extracted
                                        st.rerun()
                                    except Exception as e:
                                        st.error(f"เกิดข้อผิดพลาดจาก Typhoon OCR: {e}")
                    else:
                        st.info("หน้านี้เป็น PDF ภาพสแกน กดปุ่มด้านล่างเพื่อถอดข้อความด้วย Typhoon OCR")
                        if st.button("🔍 ถอดข้อความด้วย Typhoon OCR", type="secondary"):
                            if not typhoon_key:
                                st.error("กรุณาใส่ Typhoon API Key ก่อนใช้งาน OCR ครับ")
                            else:
                                with st.spinner("🌪️ Typhoon OCR กำลังอ่านภาพภาษาไทย (250 DPI)..."):
                                    try:
                                        high_res_img = doc[page_idx].get_pixmap(dpi=250).tobytes("png")
                                        extracted = run_typhoon_ocr(typhoon_key, high_res_img)
                                        if extracted.strip():
                                            st.session_state.ocr_cache[page_idx] = extracted
                                        st.rerun()
                                    except Exception as e:
                                        st.error(f"เกิดข้อผิดพลาดจาก Typhoon OCR: {e}")
            else:
                current_text = sec_data["content"]

            if current_text:
                edited_text = st.text_area(
                    f"เนื้อหาใน {selected_section} (ตรวจสอบและแก้ไขคำผิดก่อนวิเคราะห์ได้):",
                    value=current_text,
                    height=200,
                    key=f"text_{selected_section}",
                )
                if st.button("🧠 1. วิเคราะห์ตัวละครและแบ่งเสียงรายวรรค", type="secondary"):
                    if not gemini_key:
                        st.error("กรุณาใส่ Gemini API Key ก่อนเริ่มวิเคราะห์ครับ")
                    elif not edited_text.strip():
                        st.warning("เนื้อหาว่างเปล่าครับ")
                    else:
                        with st.spinner("🧠 Gemini กำลังวิเคราะห์บทพูดและตัวละครทีละวรรค..."):
                            try:
                                raw_lines = parse_script_with_gemini(gemini_key, edited_text)
                                formatted_lines = []
                                for idx, item in enumerate(raw_lines):
                                    v_code = item.get("voice_type", "narrator")
                                    v_thai = VOICE_CODE_TO_THAI.get(v_code, "📖 ผู้บรรยาย")
                                    formatted_lines.append(
                                        {
                                            "วรรคที่": idx + 1,
                                            "ตัวละคร": item.get("character", "ผู้บรรยาย"),
                                            "โทนเสียงที่ใช้": v_thai,
                                            "ข้อความที่จะอ่าน": item.get("text", ""),
                                        }
                                    )
                                st.session_state.analyzed_script = formatted_lines
                                st.session_state.analyzed_section_key = selected_section
                            except Exception as e:
                                st.error(f"เกิดข้อผิดพลาดระหว่างวิเคราะห์: {e}")

            if st.session_state.analyzed_script and st.session_state.analyzed_section_key == selected_section:
                st.markdown("### 📋 ผลการวิเคราะห์เสียงรายวรรค")
                st.caption("คุณสามารถคลิกเปลี่ยน 'โทนเสียงที่ใช้' หรือแก้ไขข้อความในตารางด้านล่างได้ทันทีหาก AI เลือกไม่ตรงใจ")
                edited_df = st.data_editor(
                    st.session_state.analyzed_script,
                    column_config={
                        "วรรคที่": st.column_config.NumberColumn("วรรคที่", disabled=True, width="small"),
                        "ตัวละคร": st.column_config.TextColumn("ตัวละคร", width="small"),
                        "โทนเสียงที่ใช้": st.column_config.SelectboxColumn(
                            "โทนเสียงที่ใช้",
                            options=list(THAI_TO_VOICE_CODE.keys()),
                            required=True,
                            width="medium",
                        ),
                        "ข้อความที่จะอ่าน": st.column_config.TextColumn("ข้อความที่จะอ่าน", width="large"),
                    },
                    use_container_width=True,
                    hide_index=True,
                    key=f"editor_{selected_section}",
                )
                if st.button("🚀 2. สร้างเสียงพากย์ตามตารางด้านบน", type="primary"):
                    final_lines = []
                    for row in edited_df:
                        v_code = THAI_TO_VOICE_CODE.get(row["โทนเสียงที่ใช้"], "narrator")
                        final_lines.append(
                            {
                                "character": row["ตัวละคร"],
                                "voice_type": v_code,
                                "text": row["ข้อความที่จะอ่าน"],
                            }
                        )
                    st.info("🔊 กำลังสังเคราะห์เสียงพากย์ตามลำดับวรรค...")
                    p_bar = st.progress(0)
                    try:
                        chapter_seg = asyncio.run(synthesize_chapter_segment(final_lines, custom_profiles, p_bar))
                        audio_bytes = segment_to_mp3_bytes(chapter_seg)
                        safe_filename = re.sub(r'[^\w\s-]', '', selected_section.split('/')[0]).strip().replace(' ', '_')
                        st.success("🎉 สร้างเสียงพากย์เสร็จสมบูรณ์!")
                        st.audio(audio_bytes, format="audio/mp3")
                        st.download_button(
                            label=f"📥 ดาวน์โหลดไฟล์เสียง ({safe_filename}.mp3)",
                            data=audio_bytes,
                            file_name=f"{safe_filename}.mp3",
                            mime="audio/mp3",
                        )
                    except Exception as e:
                        st.error(f"เกิดข้อผิดพลาดระหว่างสร้างเสียง: {e}")

        with tab_batch:
            st.markdown("ระบุช่วงหน้าหรือตอนที่ต้องการสร้างเสียงรวดเดียว")
            col_range, col_info = st.columns([2, 1])
            with col_range:
                range_input = st.text_input(
                    "🔢 ระบุช่วงหน้า/ตอน (เช่น 1-5 หรือ 1, 3, 5-8 หรือ all):",
                    value=f"1-{min(5, len(section_keys))}",
                )
                selected_indices = parse_page_ranges(range_input, len(section_keys))
                selected_batch = [section_keys[i] for i in selected_indices]
            with col_info:
                st.metric("จำนวนที่เลือกทั้งหมด", f"{len(selected_batch)} หน้า/ตอน")

            output_mode = st.radio(
                "🎧 เลือกรูปแบบไฟล์ผลลัพธ์:",
                options=["🎵 รวมเป็นไฟล์ MP3 เดียวยาวต่อเนื่อง", "📦 แยกไฟล์รายหน้า/ตอน แล้วรวมเป็นไฟล์ ZIP"],
                index=0,
                horizontal=True,
            )
            pause_sec = 1.0
            if output_mode == "🎵 รวมเป็นไฟล์ MP3 เดียวยาวต่อเนื่อง":
                pause_sec = st.slider(
                    "⏱️ เว้นจังหวะเงียบระหว่างรอยต่อหน้า/ตอน (วินาที):",
                    min_value=0.0,
                    max_value=5.0,
                    value=1.0,
                    step=0.5,
                )

            if selected_batch:
                with st.expander(f"👁️ ตรวจสอบรายชื่อ {len(selected_batch)} รายการที่เลือก", expanded=False):
                    for idx_num, item_name in zip(selected_indices, selected_batch):
                        st.write(f"- ลำดับที่ {idx_num + 1}: {item_name}")
            else:
                st.warning(f"รูปแบบไม่ถูกต้อง หรือเลขเกินจำนวนที่มี (กรุณาระบุเลขระหว่าง 1 ถึง {len(section_keys)})")

            if st.button(
                f"🚀 เริ่มสร้างเสียงทั้งหมด ({len(selected_batch)} รายการ)",
                type="primary",
                disabled=len(selected_batch) == 0,
            ):
                if not gemini_key:
                    st.error("กรุณาใส่ Gemini API Key ก่อนเริ่มทำงานครับ")
                else:
                    has_scanned = any(sections[k]["type"] == "scanned_pdf" for k in selected_batch)
                    if has_scanned and not typhoon_key:
                        st.error("ในรายการที่เลือกมีหน้าภาพสแกนรวมอยู่ กรุณาใส่ Typhoon API Key ด้วยครับ")
                    else:
                        overall_progress = st.progress(0)
                        status_text = st.empty()
                        success_count = 0
                        base_name = uploaded_file.name.rsplit('.', 1)[0]
                        is_merge_mp3 = (output_mode == "🎵 รวมเป็นไฟล์ MP3 เดียวยาวต่อเนื่อง")
                        merged_audio = AudioSegment.empty()
                        zip_buffer = io.BytesIO()
                        zip_file = None if is_merge_mp3 else zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED)

                        try:
                            for loop_idx, (orig_idx, sec_name) in enumerate(zip(selected_indices, selected_batch)):
                                status_text.info(f"⏳ กำลังประมวลผล ({loop_idx+1}/{len(selected_batch)}): {sec_name}")
                                sec_data = sections[sec_name]
                                text_content = ""
                                if sec_data["type"] == "scanned_pdf":
                                    page_idx = sec_data["page_index"]
                                    if page_idx in st.session_state.ocr_cache:
                                        text_content = st.session_state.ocr_cache[page_idx]
                                    else:
                                        status_text.info(f"🌪️ กำลังอ่านภาพสแกนด้วย Typhoon OCR ({sec_name})...")
                                        with fitz.open(stream=sec_data["pdf_bytes"], filetype="pdf") as doc:
                                            high_res_img = doc[page_idx].get_pixmap(dpi=250).tobytes("png")
                                        text_content = run_typhoon_ocr(typhoon_key, high_res_img)
                                        if text_content.strip():
                                            st.session_state.ocr_cache[page_idx] = text_content
                                        time.sleep(2)
                                else:
                                    text_content = sec_data["content"]

                                if text_content.strip():
                                    status_text.info(f"🧠 กำลังแยกตัวละครและพากย์เสียง ({sec_name})...")
                                    script_lines = parse_script_with_gemini(gemini_key, text_content)
                                    chapter_seg = asyncio.run(synthesize_chapter_segment(script_lines, custom_profiles))
                                    if is_merge_mp3:
                                        if len(merged_audio) > 0 and pause_sec > 0:
                                            merged_audio += AudioSegment.silent(duration=int(pause_sec * 1000))
                                        merged_audio += chapter_seg
                                    else:
                                        mp3_bytes = segment_to_mp3_bytes(chapter_seg)
                                        clean_title = re.sub(r'[^\w\s-]', '', sec_name.split('/')[0]).strip().replace(' ', '')
                                        mp3_filename = f"{orig_idx+1:03d}{clean_title}.mp3"
                                        zip_file.writestr(mp3_filename, mp3_bytes)
                                    success_count += 1
                                overall_progress.progress((loop_idx + 1) / len(selected_batch))

                            if zip_file:
                                zip_file.close()
                            status_text.success(f"🎉 สร้างเสียงพากย์สำเร็จทั้งหมด {success_count} หน้า/ตอน!")
                            safe_range_label = re.sub(r'[^0-9a-zA-Z-]', '_', range_input.strip())
                            if is_merge_mp3:
                                final_mp3_bytes = segment_to_mp3_bytes(merged_audio)
                                out_name = f"{base_name}part{safe_range_label}.mp3"
                                st.audio(final_mp3_bytes, format="audio/mp3")
                                st.download_button(
                                    label=f"📥 ดาวน์โหลดไฟล์ MP3 ต่อเนื่อง ({out_name})",
                                    data=final_mp3_bytes,
                                    file_name=out_name,
                                    mime="audio/mp3",
                                    type="primary",
                                )
                            else:
                                out_name = f"{base_name}part{safe_range_label}.zip"
                                st.download_button(
                                    label=f"📥 ดาวน์โหลดไฟล์ ZIP ทั้งหมด ({out_name})",
                                    data=zip_buffer.getvalue(),
                                    file_name=out_name,
                                    mime="application/zip",
                                    type="primary",
                                )
                        except Exception as e:
                            if zip_file:
                                zip_file.close()
                            st.error(f"เกิดข้อผิดพลาดระหว่างประมวลผล: {e}")
