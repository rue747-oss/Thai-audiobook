# 📚 AI Thai Audiobook Pro

เว็บแอปพลิเคชันสำหรับอ่านออกเสียงภาษาไทยแยกตามตัวละครและช่วงวัย จากไฟล์ PDF (รองรับภาพสแกนด้วย Typhoon OCR), Word (.docx) และ Text (.txt)

## วิธีติดตั้งและ Deploy บน Streamlit Cloud
1. อัปโหลดไฟล์ `app.py`, `requirements.txt` และ `packages.txt` ขึ้น GitHub Repository
2. เชื่อมต่อ Repository กับ Streamlit Cloud
3. ตั้งค่า Secrets ในหน้า Settings > Secrets ของ Streamlit Cloud:
```toml
GEMINI_API_KEY = "your_gemini_api_key"
TYPHOON_API_KEY = "your_typhoon_api_key"
```
