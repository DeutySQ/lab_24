# ЛР 24 — NLP: как компьютер читает отзывы

**Дисциплина:** ДУП.03 «Введение в технологии искусственного интеллекта»
**Группа:** ИИ-13
**Студент:** <Фамилия Имя>
**Преподаватель:** Дрыгваль Валерия Станиславовна

## Цель работы

Освоить токенизацию, TF-IDF и текстовый классификатор; научиться отличать
классическую модель (TF-IDF + логистическая регрессия) от трансформера,
и понять, почему даже хорошие алгоритмы ошибаются на сарказме и отрицаниях.

## Команды запуска

```bash
python -m venv .venv
# Windows PowerShell:
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe main.py
# Linux / macOS:
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python main.py