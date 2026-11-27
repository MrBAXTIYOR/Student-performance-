# Talabalar muvaffaqiyatini bashorat qilish

FastAPI (backend) + HTML/TailwindCSS/JS (frontend).

## Papka tuzilishi

```
student-predictor/
├── main.py                  # FastAPI backend
├── index.html               # Frontend
├── requirements.txt         # Kutubxonalar
└── models/
    ├── linear_regression_model.pkl
    └── scaler.pkl
```

## Ishga tushirish

1. Python 3.10+ o'rnatilganini tekshiring: `python --version`
2. Loyiha papkasiga kiring: `cd student-predictor`
3. Virtual muhit yarating va yoqing:
   - Windows: `python -m venv venv` keyin `venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv venv` keyin `source venv/bin/activate`
4. Kutubxonalarni o'rnating: `pip install -r requirements.txt`
5. Serverni ishga tushiring: `uvicorn main:app --reload`
6. Brauzerda oching: http://127.0.0.1:8000

API hujjatlari (sinab ko'rish uchun): http://127.0.0.1:8000/docs

## API ni terminaldan sinash

```
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"hours_studied":7,"previous_scores":75,"extracurricular_activities":1,"sleep_hours":7,"sample_papers_practiced":5}'
```

Javob: `{"prediction":67.2,"raw_prediction":67.226,"level":"mid"}`

## Muhim eslatmalar

- `scikit-learn==1.6.1` versiyasi qat'iy yozilgan: modellar shu versiyada saqlangan.
  Boshqa versiyada ogohlantirish yoki noto'g'ri natija chiqishi mumkin.
- `index.html` ni boshqa joydan (Live Server, file://) ochsangiz ham ishlaydi,
  lekin backend baribir ishlab turishi kerak.
- Production'da `main.py` dagi `allow_origins=["*"]` o'rniga o'z domeningizni yozing.
