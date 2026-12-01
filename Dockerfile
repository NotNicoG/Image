FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pagepicker pagepicker
COPY fonts fonts
COPY bot.py solver.py pdf_report.py ./
CMD ["python", "bot.py"]
