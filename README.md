# Stress Detection in IT Professionals

An end-to-end **Django + Computer Vision + Deep Learning** workplace wellness and stress monitoring platform built for IT teams. It combines real-time facial expression classification (TensorFlow/Keras CNN), multi-person FaceNet (`InceptionResnetV1`) identity matching, live Laptop Webcam & CCTV (`RTSP`/`HTTP`) MJPEG streaming, End-of-Day (EOD) scheduled capture, automated Daily & Monthly reporting, `.xlsx` Excel exports, and direct SMTP executive/employee dispatch.

---

## Key Features

### 1. Emotion-to-Stress Classification & Temporal Smoothing
- Classifies 7 facial expressions (`angry`, `disgusted`, `fearful`, `happy`, `neutral`, `sad`, `surprised`) via a `48x48` grayscale CNN (`model.h5`) with OpenCV Haar Cascade face cropping (`haarcascade_frontalface_default.xml`).
- Maps expressions to IT workplace stress levels:
  - **High Stress:** `angry`, `fearful`, `disgusted`
  - **Moderate / Mild Stress:** `sad`, `surprised`
  - **Low / No Stress (Normal):** `happy`, `neutral`
- **Confidence Threshold & Rolling-Window Smoothing (`TemporalStressSmoother`):** Evaluates predictions across a configurable rolling frame window so brief expressions (e.g., a sudden `surprised` look) or low-confidence frames do not falsely trigger High Stress alerts.

### 2. Multi-Person FaceNet Identification (Zero Collisions & Zero Duplicates)
- Uses L2-normalized 512-d **FaceNet (`vggface2`)** embeddings (`ml_engine/face_identity.py`) for one-to-one collision-free matching across multiple people in the same frame.
- `DailyPersonStressSummary` enforces a database-level `UniqueConstraint(fields=["person", "date"])` so each employee has exactly one consolidated daily record with zero duplicate entries.

### 3. Employee Self-Onboarding (0% → 100% Live Biometric Verification)
- Dedicated self-registration portal (`/EmployeeRegister/`) with Aadhaar/Android-style multi-angle live face scanning (`20% → 40% → 60% → 80% → 100%`).
- Rejects face swaps mid-scan, stores all 5 verification captures in `EmployeeFaceSample`, computes a centroid FaceNet embedding, and presents a **Welcome Aboard** confirmation pending Admin approval.
- Admins can review all captured verification photos, **Approve / Reject**, **Create**, **Edit / Update** (Employee ID, Email, Name, Department, Photo), or **Delete** profiles in `/AdminPersons/`.

### 4. Live Camera, CCTV & End-of-Day (EOD) Scheduled Capture
- Supports both **Laptop Webcam (`cv2.VideoCapture(0)` with `CAP_DSHOW` on Windows)** and **IP/CCTV Camera URLs (`rtsp://`, `http://`)** streamed to the browser via MJPEG (`StreamingHttpResponse`).
- Configurable **EOD Schedule (`CaptureScheduleConfig`)**: select `Start Time` and `End Time` for automatic background capture (`streaming/eod_scheduler.py`) or arm live browser auto-start/stop, plus optional scheduled CEO report dispatch.

### 5. Admin Command Dashboard, Excel Export & Direct SMTP Email
- **Admin-Only Portal:** Executive login (`/`) with unified sidebar for **Executive Dashboard**, **Live Camera & CCTV**, **People & Face ID**, and **Daily & Monthly Reports**.
- **Daily, Time-Window & Monthly Reports (`/AdminReports/`):** View entire daily reports, filter by End-of-Day time window, inspect monthly trends, and audit every action taken.
- **Extract as Excel (`.xlsx`):** Multi-sheet formatted workbook (Daily Report, Monthly Summary, Admin Actions Log).
- **Direct SMTP Protocol Dispatch (`.env`):** Sends CEO executive briefings (with `.xlsx` attachment) and confidential employee wellness messages directly over SMTP using `ADMIN_EMAIL`, `ADMIN_APP_PASSWORD`, `CEO_EMAIL`, and auto-appended `EMAIL_SIGNATURE` from `.env`.

---

## Project Structure

```text
StressDetection/
├── StressDetection/          # Django settings, URLs, root views, WSGI
├── ml_engine/                # CNN training/inference, stress mapping, FaceNet matcher
├── streaming/                # OpenCV webcam/CCTV MJPEG streamer & EOD background scheduler
├── admins/                   # Admin dashboard, CRUD, Excel export, CEO & SMTP reporting
├── users/                    # Models, migrations, self-registration, tests
├── assets/
│   ├── static/               # Bootstrap, FontAwesome, CSS/JS assets
│   └── templates/            # Executive Login, Dashboard, Live Monitor, Onboarding, Reports
├── media/                    # Sample test data & runtime uploads
├── kerasmodel.py             # CLI script for training, evaluation, and desktop preview
├── model.h5                  # Pre-trained 7-class facial expression CNN weights
├── haarcascade_frontalface_default.xml
├── requirements.txt
├── .env.example
└── manage.py
```

---

## Quick Start Setup

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```
Edit `.env`:
```env
DJANGO_SECRET_KEY=your-django-secret-key
ADMIN_EMAIL=your-admin-email@gmail.com
ADMIN_APP_PASSWORD=
CEO_EMAIL=ceo@company.com
EMAIL_HOST=smtp.gmail.com
EMAIL_PORT=587
EMAIL_USE_TLS=True
EMAIL_SIGNATURE="Best Regards,\nHR & IT Stress Monitoring Admin\nStress Detection in IT Professionals"
```
> **Note:** For Gmail, enable 2-Step Verification and generate a 16-character **App Password** under Google Account → Security → App passwords.

### 3. Apply Database Migrations & Run Server
```bash
python manage.py migrate
python manage.py runserver 127.0.0.1:8000 --noreload
```
Open **http://127.0.0.1:8000/** in your browser.
- **Employee Self-Registration:** `http://127.0.0.1:8000/EmployeeRegister/`
- **Admin Dashboard:** Sign in on `/` with your administrator credentials.

---

## Training & Evaluation (Optional)
If you place the 7-class facial expression dataset under `data/train/<emotion>/` and `data/test/<emotion>/` (`angry`, `disgusted`, `fearful`, `happy`, `neutral`, `sad`, `surprised`):
```bash
python kerasmodel.py --mode train --epochs 25
python kerasmodel.py --mode evaluate
```

## Running Automated Tests
```bash
python manage.py check
python manage.py test users
```
