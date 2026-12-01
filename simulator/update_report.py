"""Добавляет подтверждённые результаты Нейросимулятора в текущую редакцию отчёта."""
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt

FOLDER = Path(__file__).resolve().parent
REPORT = FOLDER.parent / "Самостоятельная работа.docx"
HEADING = "12 Проверка в Нейросимуляторе"


def insert_figure(anchor, image, caption):
    p = anchor.insert_paragraph_before()
    p.alignment = 1
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FOLDER / image), width=Cm(12))
    p = anchor.insert_paragraph_before()
    p.alignment = 1
    p.paragraph_format.keep_together = True
    run = p.add_run(caption)
    run.font.size = Pt(10)
    run.italic = True


def main():
    doc = Document(REPORT)
    if any(p.text == HEADING for p in doc.paragraphs):
        return
    headings = [p for p in doc.paragraphs if p.style.name == "Heading 1"]
    anchor = next(p for p in headings if p.text.startswith("12 "))
    sources = next(p for p in headings if p.text.startswith("13 "))
    caption = next((p for p in doc.paragraphs if p.text.startswith("Рисунок 4. Архитектура")), None)
    if caption is None:
        start = anchor
    else:
        paragraphs = doc.paragraphs
        position = next(i for i, p in enumerate(paragraphs) if p._p is caption._p)
        start = paragraphs[position - 2]
    h = start.insert_paragraph_before(HEADING, style="Heading 1")
    h.paragraph_format.page_break_before = True
    if caption is None:
        anchor.insert_paragraph_before("Для проверки в Нейросимуляторе спроектирован персептрон с 23 входами, 16 скрытыми элементами и одним выходом. На скрытом и выходном слоях выбрана сигмоида.")
        insert_figure(anchor, "architecture.png", "Рисунок 4. Архитектура персептрона 23 → 16 → 1 в Нейросимуляторе")
    anchor.insert_paragraph_before("Из-за задержки импорта полной обучающей таблицы для отдельного прогона отобрали 1 200 записей из циклов 2011–2014 гг., включая 45 положительных. Персептрон обучался обратным распространением ошибки со скоростью 0,08 в течение 30 эпох. На последней отображённой эпохе № 29 максимальная ошибка составила 0,991424, средняя — 0,005245 по показаниям программы (рисунок 5).")
    insert_figure(anchor, "training.png", "Рисунок 5. Ошибки обучения персептрона в Нейросимуляторе по эпохам")
    anchor.insert_paragraph_before("На 1 000 валидационных записях 2015–2016 гг. ROC-AUC составила 0,762. Порог 0,0787 выбрали по валидации для выделения 100 записей. Из 42 положительных случаев он обнаружил 14, пропустил 28 и отметил 86 отрицательных записей.")
    anchor.insert_paragraph_before("На независимых 1 000 тестовых записях 2017–2018 гг. ROC-AUC составила 0,676, AP — 0,101. Тот же порог выделил 97 записей. Он обнаружил 9 из 46 положительных случаев (19,6 %) и пропустил 37. Среди выделенных было 88 отрицательных записей. При пороге 0,5 получено ноль положительных прогнозов. На рисунке 6 показана тестовая таблица с эталонной меткой D1 и выходом сети Y1.")
    insert_figure(anchor, "test_outputs.png", "Рисунок 6. Итоговая проверка в Нейросимуляторе. Справа показаны эталонные метки D1 и выходы сети Y1")
    anchor.insert_paragraph_before("Проверка подтверждает, что небольшая сеть выделяет часть положительных записей на более позднем цикле. Снижение полноты с 33,3 % до 19,6 % показывает, что валидационная оценка при выбранном пороге оказалась выше тестовой. Здесь использованы сокращённые выборки и сигмоида в скрытом слое. Поэтому полученные числа характеризуют отдельный прогон в Нейросимуляторе.")
    anchor.runs[0].text = anchor.runs[0].text.replace("12 ", "13 ", 1)
    sources.runs[0].text = sources.runs[0].text.replace("13 ", "14 ", 1)
    doc.save(REPORT)


if __name__ == "__main__":
    main()
