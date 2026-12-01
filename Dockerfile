FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pagepicker pagepicker
COPY bot.py solver.py ./
CMD ["python", "bot.py"]
