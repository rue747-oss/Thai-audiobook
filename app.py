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
import fitz  # PyMuPDF
from docx import Document
from pydantic import BaseModel
from google import genai
from google.genai import types
from openai import OpenAI
import edge_tts
from pydub import AudioSegment

# --- ตั้งค่าหน้าเว็บ ---
st.set_page_config(page_title="AI Thai Audiobook Pro", page_icon="📚", layout="centered")
st.title("📚 อ่านนิยายแยกเสียงตัวละคร (ฉบับสมบูรณ์)")

# --- เก็บข้อมูลชั่วคราวใน Session State ---
if "preview_audios" not in st.session_state:
    st.session_state.preview_audios = {}
if "ocr_cache" not in st.session_state:
    st.session_state.ocr_cache = {}
if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = None

# --- โครงสร้างข้อมูลสำหรับให้ AI ตอบกลับ ---
class DialogueLine(BaseModel):
    character: str
    voice_type: str  # narrator, male_adult, female_adult, child, elder_male, elder_female
    text: str

class Script(BaseModel):
    lines: list[DialogueLine]

# --- ฟังก์ชันเรียก Typhoon OCR อ่านภาพ ---
def run_typhoon_ocr(typhoon_key, image_bytes):
    client = OpenAI(
        api_key=typhoon_key,
        base_url="https://api.opentyphoon.ai/v1"
    )
    b64_img = base64.b64encode(image_bytes).decode("utf-8")
    
    prompt = (
        "Extract all Thai and English text from this document image accurately. "
        "Return only the clean plain text without markdown formatting, tables, or explanations."
    )
    
    response = client.chat.completions.create(
        model="typhoon-ocr",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64_img}"}
                    }
                ]
            }
        ],
        max_tokens=4096,
        temperature=0.1,
    )
    raw_md = response.choices[0].message.content
    clean_text = re.sub(r'[#*`_~>]', '', raw_md).strip()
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
                "type": "text", "content": "\n".join(current_chunk)
            }
            current_chunk = [line]
            current_len = len(line)
            part_num += 1
        else:
            current_chunk.append(line)
            current_len += len(line) + 1
            
    if current_chunk:
        chapters[f"ช่วงที่ {part_num} (ประมาณ {current_len:,} ตัวอักษร)"] = {
            "type": "text", "content": "\n".join(current_chunk)
        }
        
    return chapters

# --- ฟังก์ชันดึงข้อมูลจากไฟล์ ---
def extract_sections(uploaded_file):
    ext = uploaded_file.name.split('.')[-1].lower()
    sections = {}
    file_bytes = uploaded_file.getvalue()
    
    if ext == "pdf":
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        total_pages = len(doc)
        for i, page in enumerate(doc):
            page_text = page.get_text().strip()
            if len(page_text) > 15:
                sections[f"หน้า {i+1} / {total_pages}"] = {
                    "type": "text",
                    "content": page_text
                }
            else:
                sections[f"หน้า {i+1} / {total_pages} 🖼️ (ภาพสแกน)"] = {
                    "type": "scanned_pdf",
                    "page_index": i,
                    "pdf_bytes": file_bytes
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
    prompt = f"""
    วิเคราะห์ข้อความภาษาไทยต่อไปนี้ และแยกเป็นบทบรรยายและบทพูดของตัวละครตามลำดับ
    เลือก voice_type ที่ตรงกับเพศและช่วงวัยของตัวละครมากที่สุดจาก 6 ตัวเลือกนี้เท่านั้น:
    - "narrator" : บทบรรยายทั่วไป
    - "male_adult" : ตัวละครผู้ชาย (วัยรุ่นหรือผู้ใหญ่)
    - "female_adult" : ตัวละครผู้หญิง (วัยรุ่นหรือผู้ใหญ่)
    - "child" : ตัวละครเด็ก (ทั้งเด็กชายและเด็กหญิง)
    - "elder_male" : ตัวละครชายสูงอายุ (คุณตา คุณปู่ ลุงแก่)
    - "elder_female" : ตัวละครหญิงสูงอายุ (คุณยาย คุณย่า ป้าแก่)
    
    ข้อความ:
    {raw_text}
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Script,
            temperature=0.2,
        ),
    )
    return json.loads(response.text)["lines"]

# --- ฟังก์ชันสร้างเสียงสั้นๆ สำหรับปุ่ม Preview ---
async def generate_preview_bytes(text, voice_name, rate, pitch):
    rate_str = f"{rate:+d}%"
    pitch_str = f"{pitch:+d}Hz"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp_path = tmp.name
    try:
        communicate = edge_tts.Communicate(text, voice_name, rate=rate_str, pitch=pitch_str)
        await communicate.save(tmp_path)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# --- ฟังก์ชันสร้างเสียง 1 ตอน คืนค่าเป็น bytes ---
async def synthesize_chapter_audio(lines, voice_profiles, progress_bar=None):
    combined_audio = AudioSegment.empty()
    with tempfile.TemporaryDirectory() as temp_dir:
        for idx, line in enumerate(lines):
            v_type = line.get("voice_type", "narrator")
            profile = voice_profiles.get(v_type, voice_profiles["narrator"])
            
            voice_name = profile["voice"]
            rate_str = f"{profile['rate']:+d}%"
            pitch_str = f"{profile['pitch']:+d}Hz"
            
            text = line.get("text", "").strip()
            if text:
                temp_file = os.path.join(temp_dir, f"part_{idx}.mp3")
                communicate = edge_tts.Communicate(text, voice_name, rate=rate_str, pitch=pitch_str)
                await communicate.save(temp_file)
                
                segment = AudioSegment.from_mp3(temp_file)
                combined_audio += segment + AudioSegment.silent(duration=300)
                
            if progress_bar:
                progress_bar.progress((idx + 1) / len(lines))
                
        output_path = os.path.join(temp_dir, "output.mp3")
        combined_audio.export(output_path, format="mp3")
        with open(output_path, "rb") as f:
            return f.read()

# --- ส่วนจัดการ API Keys ---
gemini_key = st.secrets.get("GEMINI_API_KEY", "")
typhoon_key = st.secrets.get("TYPHOON_API_KEY", "")

if not gemini_key or not typhoon_key:
    with st.expander("🔑 ตั้งค่า API Keys", expanded=True):
        if not gemini_key:
            gemini_key = st.text_input("Gemini API Key (จำเป็นต้องใช้)", type="password")
        if not typhoon_key:
            typhoon_key = st.text_input("Typhoon API Key (สำหรับอ่าน PDF ภาพสแกน)", type="password")

# --- ส่วนปรับแต่งโทนเสียงตัวละคร ---
default_profiles = {
    "narrator": {
        "label": "📖 ผู้บรรยาย", "voice": "th-TH-PremwadeeNeural", "rate": 0, "pitch": 0,
        "sample": "กาลครั้งหนึ่งนานมาแล้ว ณ หมู่บ้านเล็กๆ กลางหุบเขาอันเงียบสงบ"
    },
    "male_adult": {
        "label": "👨 ชาย (ผู้ใหญ่)", "voice": "th-TH-NiwatNeural", "rate": 0, "pitch": 0,
        "sample": "ไม่ต้องห่วงครับ เดี๋ยวเรื่องนี้ผมจัดการให้เรียบร้อยเอง"
    },
    "female_adult": {
        "label": "👩 หญิง (ผู้ใหญ่)", "voice": "th-TH-PremwadeeNeural", "rate": 5, "pitch": 5,
        "sample": "ขอบคุณมากเลยนะคะ ฉันดีใจจริงๆ ที่ได้พบคุณที่นี่"
    },
    "child": {
        "label": "🧒 เด็ก", "voice": "th-TH-PremwadeeNeural", "rate": 10, "pitch": 35,
        "sample": "สวัสดีฮะ วันนี้เราจะไปเที่ยวสวนสนุกกันใช่ไหมครับ"
    },
    "elder_male": {
        "label": "👴 ชายสูงอายุ", "voice": "th-TH-NiwatNeural", "rate": -15, "pitch": -18,
        "sample": "เอ้า... ค่อยๆ เดินนะลูก ทางข้างหน้ามันลื่น เดี๋ยวจะหกล้มเอา"
    },
    "elder_female": {
        "label": "👵 หญิงสูงอายุ", "voice": "th-TH-PremwadeeNeural", "rate": -15, "pitch": -12,
        "sample": "ยายทำขนมเตรียมไว้ให้หลานเยอะแยะเลย กินให้อิ่มนะลูก"
    },
}

custom_profiles = {}

with st.expander("🎛️ ปรับแต่งโทนเสียงและกดฟังตัวอย่าง (Preview)", expanded=False):
    st.caption("ปรับค่า Rate (%) และ Pitch (Hz) แล้วกดปุ่ม '🔊 ฟังตัวอย่าง' เพื่อเช็กเสียงก่อนสร้างไฟล์จริง")
    for key, cfg in default_profiles.items():
        col_title, col_btn = st.columns([3, 1.2])
        with col_title:
            st.markdown(f"**{cfg['label']}**")
        with col_btn:
            preview_clicked = st.button("🔊 ฟังตัวอย่าง", key=f"btn_{key}", use_container_width=True)
            
        c1, c2, c3 = st.columns([2, 1.5, 1.5])
        with c1:
            v = st.selectbox(
                "เสียงหลัก", 
                ["th-TH-PremwadeeNeural", "th-TH-NiwatNeural"], 
                index=0 if cfg["voice"] == "th-TH-PremwadeeNeural" else 1,
                key=f"v_{key}",
                label_visibility="collapsed"
            )
        with c2:
            r = st.slider("ความเร็ว (%)", -50, 50, cfg["rate"], key=f"r_{key}")
        with c3:
            p = st.slider("ระดับเสียง (Hz)", -50, 50, cfg["pitch"], key=f"p_{key}")
            
        custom_profiles[key] = {"voice": v, "rate": r, "pitch": p}
        
        if preview_clicked:
            with st.spinner("กำลังสร้างเสียงตัวอย่าง..."):
                audio_data = asyncio.run(generate_preview_bytes(cfg["sample"], v, r, p))
                st.session_state.preview_audios[key] = audio_data
                
        if key in st.session_state.preview_audios:
            st.audio(st.session_state.preview_audios[key], format="audio/mp3")
        st.divider()

# --- ส่วนอัปโหลดไฟล์ ---
uploaded_file = st.file_uploader("📂 อัปโหลดไฟล์นิยาย/บทความ (.pdf, .docx, .txt)", type=["pdf", "docx", "txt"])

if uploaded_file:
    if st.session_state.last_uploaded_file != uploaded_file.name:
        st.session_state.ocr_cache = {}
        st.session_state.last_uploaded_file = uploaded_file.name
        
    sections = extract_sections(uploaded_file)
    
    if not sections:
        st.warning("ไม่พบเนื้อหาในไฟล์ครับ")
    else:
        st.success(f"พบเนื้อหาทั้งหมด **{len(sections)}** หน้า/ตอน")
        section_keys = list(sections.keys())
        
        tab_single, tab_batch = st.tabs(["📖 อ่านทีละหน้า/ตอน (แก้ไขข้อความได้)", "📦 สร้างรวดเดียวหลายตอน (ดาวน์โหลด ZIP)"])
        
        # ==========================================
        # แท็บที่ 1: อ่านทีละหน้า/ตอน
        # ==========================================
        with tab_single:
            selected_section = st.selectbox("📑 เลือกหน้า หรือ ตอนที่ต้องการอ่าน:", section_keys)
            sec_data = sections[selected_section]
            current_text = ""
            
            if sec_data["type"] == "scanned_pdf":
                page_idx = sec_data["page_index"]
                doc = fitz.open(stream=sec_data["pdf_bytes"], filetype="pdf")
                
                with st.expander("👁️ ดูภาพต้นฉบับของหน้านี้", expanded=False):
                    st.image(doc[page_idx].get_pixmap(dpi=150).tobytes("png"), use_container_width=True)
                    
                if page_idx in st.session_state.ocr_cache:
                    current_text = st.session_state.ocr_cache[page_idx]
                else:
                    st.info("หน้านี้เป็น PDF ภาพสแกน กดปุ่มด้านล่างเพื่อถอดข้อความด้วย Typhoon OCR")
                    if st.button("🔍 ถอดข้อความด้วย Typhoon OCR", type="secondary"):
                        if not typhoon_key:
                            st.error("กรุณาใส่ Typhoon API Key ก่อนใช้งาน OCR ครับ")
                        else:
                            with st.spinner("🌪️ Typhoon OCR กำลังอ่านภาพภาษาไทย..."):
                                try:
                                    high_res_img = doc[page_idx].get_pixmap(dpi=200).tobytes("png")
                                    extracted = run_typhoon_ocr(typhoon_key, high_res_img)
                                    st.session_state.ocr_cache[page_idx] = extracted
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"เกิดข้อผิดพลาดจาก Typhoon OCR: {e}")
            else:
                current_text = sec_data["content"]
                
            if current_text:
                edited_text = st.text_area(
                    f"เนื้อหาใน {selected_section} (ตรวจสอบและแก้ไขคำผิดก่อนพากย์ได้):", 
                    value=current_text, 
                    height=250, 
                    key=f"text_{selected_section}"
                )
                
                if st.button(f"🚀 สร้างเสียงพากย์เฉพาะ '{selected_section}'", type="primary"):
                    if not gemini_key:
                        st.error("กรุณาใส่ Gemini API Key ก่อนเริ่มสร้างเสียงครับ")
                    elif not edited_text.strip():
                        st.warning("เนื้อหาว่างเปล่าครับ")
                    else:
                        with st.spinner("🧠 Gemini กำลังวิเคราะห์บทและช่วงวัยตัวละคร..."):
                            try:
                                script_lines = parse_script_with_gemini(gemini_key, edited_text)
                                st.success(f"แยกบทสำเร็จทั้งหมด {len(script_lines)} ช่วง!")
                                
                                with st.expander("ดูสคริปต์และโทนเสียงที่ AI เลือกให้"):
                                    st.json(script_lines)
                                    
                                st.info("🔊 กำลังสังเคราะห์เสียงพากย์...")
                                p_bar = st.progress(0)
                                audio_bytes = asyncio.run(synthesize_chapter_audio(script_lines, custom_profiles, p_bar))
                                
                                safe_filename = re.sub(r'[^\w\s-]', '', selected_section.split('/')[0]).strip().replace(' ', '_')
                                st.audio(audio_bytes, format="audio/mp3")
                                st.download_button(
                                    label=f"📥 ดาวน์โหลดไฟล์เสียง ({safe_filename}.mp3)",
                                    data=audio_bytes,
                                    file_name=f"{safe_filename}.mp3",
                                    mime="audio/mp3"
                                )
                            except Exception as e:
                                st.error(f"เกิดข้อผิดพลาด: {e}")

        # ==========================================
        # แท็บที่ 2: สร้างรวดเดียวหลายตอน (รวมเป็น ZIP)
        # ==========================================
        with tab_batch:
            st.markdown("เลือกหลายหน้าหรือหลายตอนเพื่อสร้างไฟล์เสียงต่อเนื่องและรวมเป็นไฟล์ `.zip` เดียว")
            
            select_all = st.checkbox("เลือกทั้งหมดทุกหน้า/ทุกตอน")
            default_selection = section_keys if select_all else section_keys[:min(3, len(section_keys))]
            
            selected_batch = st.multiselect(
                "📑 เลือกรายการที่ต้องการสร้างเสียง:",
                options=section_keys,
                default=default_selection
            )
            
            if st.button(f"📦 เริ่มสร้างเสียงทั้งหมด ({len(selected_batch)} รายการ) และรวมเป็น ZIP", type="primary", disabled=len(selected_batch)==0):
                if not gemini_key:
                    st.error("กรุณาใส่ Gemini API Key ก่อนเริ่มทำงานครับ")
                else:
                    has_scanned = any(sections[k]["type"] == "scanned_pdf" for k in selected_batch)
                    if has_scanned and not typhoon_key:
                        st.error("ในรายการที่เลือกมีหน้าภาพสแกนรวมอยู่ กรุณาใส่ Typhoon API Key ด้วยครับ")
                    else:
                        zip_buffer = io.BytesIO()
                        overall_progress = st.progress(0)
                        status_text = st.empty()
                        success_count = 0
                        
                        try:
                            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
                                for idx, sec_name in enumerate(selected_batch):
                                    status_text.info(f"⏳ กำลังประมวลผล ({idx+1}/{len(selected_batch)}): **{sec_name}**")
                                    sec_data = sections[sec_name]
                                    text_content = ""
                                    
                                    # 1. ดึงข้อความ (ทำ OCR อัตโนมัติหากเป็นหน้าภาพสแกน)
                                    if sec_data["type"] == "scanned_pdf":
                                        page_idx = sec_data["page_index"]
                                        if page_idx in st.session_state.ocr_cache:
                                            text_content = st.session_state.ocr_cache[page_idx]
                                        else:
                                            status_text.info(f"🌪️ กำลังอ่านภาพสแกนด้วย Typhoon OCR ({sec_name})...")
                                            doc = fitz.open(stream=sec_data["pdf_bytes"], filetype="pdf")
                                            high_res_img = doc[page_idx].get_pixmap(dpi=200).tobytes("png")
                                            text_content = run_typhoon_ocr(typhoon_key, high_res_img)
                                            st.session_state.ocr_cache[page_idx] = text_content
                                            time.sleep(3)
                                    else:
                                        text_content = sec_data["content"]
                                        
                                    # 2. ให้ Gemini แยกตัวละครและสร้างไฟล์เสียง
                                    if text_content.strip():
                                        status_text.info(f"🧠 กำลังแยกตัวละครและพากย์เสียง ({sec_name})...")
                                        script_lines = parse_script_with_gemini(gemini_key, text_content)
                                        mp3_bytes = asyncio.run(synthesize_chapter_audio(script_lines, custom_profiles))
                                        
                                        clean_title = re.sub(r'[^\w\s-]', '', sec_name.split('/')[0]).strip().replace(' ', '_')
                                        mp3_filename = f"{idx+1:03d}_{clean_title}.mp3"
                                        zip_file.writestr(mp3_filename, mp3_bytes)
                                        success_count += 1
                                        
                                    overall_progress.progress((idx + 1) / len(selected_batch))
                                    
                            status_text.success(f"🎉 สร้างไฟล์เสียงสำเร็จทั้งหมด {success_count} ไฟล์!")
                            base_name = uploaded_file.name.rsplit('.', 1)[0]
                            
                            st.download_button(
                                label=f"📥 ดาวน์โหลดไฟล์ ZIP ทั้งหมด ({base_name}_audiobook.zip)",
                                data=zip_buffer.getvalue(),
                                file_name=f"{base_name}_audiobook.zip",
                                mime="application/zip",
                                type="primary"
                            )
                        except Exception as e:
                            st.error(f"เกิดข้อผิดพลาดระหว่างประมวลผล: {e}")
