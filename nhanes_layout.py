from copy import deepcopy
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
import pandas as pd
from nhanes_data import OUT,ROOT
from nhanes_documents import TITLE,ABSTRACT,REFS,SECTIONS

def blank(pattern):
    d=Document(next(ROOT.parent.glob(pattern)))
    samples=d.paragraphs
    for elem in list(d._element.body):
        if elem.tag!=qn("w:sectPr"):
            d._element.body.remove(elem)
    d.core_properties.author="Сергей Сидоров"
    d.core_properties.title=TITLE
    return d,samples

def copytext(d,source,text):
    p=d.add_paragraph()
    if source._p.pPr is not None:
        p._p.insert(0,deepcopy(source._p.pPr))
    r=p.add_run(text)
    if source.runs and source.runs[0]._r.rPr is not None:
        r._r.insert(0,deepcopy(source.runs[0]._r.rPr))
    return p

def table(d,caption,headers,rows):
    p=d.add_paragraph()
    p.paragraph_format.keep_with_next=True
    p.add_run(caption).italic=True
    t=d.add_table(rows=0,cols=len(headers))
    if "Table Grid" in d.styles:
        t.style="Table Grid"
    for i,values in enumerate([headers,*rows]):
        row=t.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if i==0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell,txt in zip(row.cells,values):
            p=cell.paragraphs[0]
            p.paragraph_format.space_after=Pt(2)
            p.paragraph_format.space_before=Pt(2)
            p.paragraph_format.first_line_indent=Cm(0)
            p.paragraph_format.line_spacing=1
            r=p.add_run(str(txt))
            r.font.name="Times New Roman"
            r.font.size=Pt(10)
            r.bold=i==0

def figure(d,file,caption):
    p=d.add_paragraph()
    p.alignment=1
    p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(OUT/file),width=Cm(15))
    p=d.add_paragraph()
    p.alignment=1
    p.paragraph_format.first_line_indent=Cm(0)
    p.paragraph_format.keep_together=True
    p.paragraph_format.space_after=Pt(3)
    p.paragraph_format.line_spacing=1
    r=p.add_run(caption)
    r.italic=True
    r.font.size=Pt(10)

def n(v,digits=3):
    return f"{v:.{digits}f}".replace(".",",")

def displays(d,i,article):
    if i==1 and not article:
        flow=pd.read_csv(OUT/"flow.csv")
        table(d,"Таблица 1. Отбор обследованных участников по циклам",["Период","Исходно","Осмотр, 20+","Включено","Ответ «да»"],
              [[f"{r.year}–{r.year+1}",r.interviewed,r.adult_exam,r.included,r.positive] for r in flow.itertuples()])
    if i==3:
        eda=pd.read_csv(OUT/"eda.csv").set_index("feature")
        table(d,"Таблица 2. Медианы до заполнения пропусков",["Показатель","Ответ «нет»","Ответ «да»","Пропуски"],
              [[label,n(eda.loc[k].median0,1),n(eda.loc[k].median1,1),int(eda.loc[k].missing)] for k,label in
              [("RIDAGEYR","Возраст, лет"),("BMXWAIST","Талия, см"),("SBP","САД, мм рт. ст."),("DBP","ДАД, мм рт. ст."),("LBXTC","Холестерин, мг/дл"),("LBXGH","HbA1c, %")]])
    if i==5:
        figure(d,"increments.png","Рисунок 1. Разность ROC-AUC персептрона при переходах от 2 к 11 и от 11 к 23 признакам. Вертикальная отметка 0 соответствует отсутствию прироста. Источник — расчёт по NHANES 2017–2018.")
        m=pd.read_csv(OUT/"metrics.csv")
        if not article:
            table(d,"Таблица 3. Девять моделей на временном тесте",["Входов","Модель","Эпоха","AUC","AP","Брайер"],[[r.features,r.model,r.epoch,n(r.auc),n(r.ap),n(r.brier,4)] for r in m.itertuples()])
        else:
            table(d,"Таблица 1. Сравнение моделей с 23 входами на 5 249 записях",["Архитектура","ROC-AUC","AP","Брайер"],[[name,n(r.auc),n(r.ap),n(r.brier,4)] for name,r in zip(["Логистическая","Персептрон","Радиально-базисная"],m[m.block=="full"].itertuples())])
        d.add_paragraph("Чтобы проверить, на какие входы опирается уже обученная сеть, выполнено по 20 случайных перестановок каждого блока между тестовыми участниками. Совместная перестановка возраста и пола уменьшила AUC в среднем на 0,147. Для липидов и HbA1c снижение составило 0,024, для общего анализа крови — 0,017. Перестановка сохраняет связи внутри блока, но может создавать редко встречающиеся сочетания между блоками.")
        if not article:
            d.add_paragraph("Этот опыт объясняет на первый взгляд противоречивый результат. Обучение без лаборатории позволяет сети использовать взаимосвязанные анкетные и физические показатели в качестве замены. Перестановка в готовой модели, напротив, нарушает информацию, которую сеть уже научилась использовать. Потеря 0,024 при перестановке липидов и HbA1c и прибавка 0,008 при добавлении всей лаборатории отвечают на разные вопросы.")
            m=pd.read_csv(OUT/"permutation.csv")
            table(d,"Таблица 3а. Потеря AUC полного персептрона при перестановке",["Блок","Среднее","Минимум","Максимум"],[[r.block,n(r.mean),n(r.minimum),n(r.maximum)] for r in m.itertuples()])
    if i==6 and not article:
        figure(d,"calibration.png","Рисунок 2. Средняя оценка и фактическая доля положительного анамнеза в пяти группах по 1 049–1 050 тестовых записей. Источник — оценки полного персептрона, NHANES 2017–2018.")
    if i==7:
        m=pd.read_csv(OUT/"subgroups.csv")
        table(d,"Таблица 4. Один порог 0,130 в разных группах",["Подвыборка","Всего","Ответ «да»","Выделено","Найдено","AUC"],
              [[name,r.n,r.positive,r.flagged,r.detected,n(r.auc)] for name,r in zip(["Все","Без пропусков","Женщины","Мужчины"],m.itertuples())])
    if i==8:
        figure(d,"freeze.png",f"Рисунок {2 if article else 3}. Средний выход сети при подстановке HbA1c в записи двух возрастных групп. Оси показывают концентрацию HbA1c и оценку положительного ответа, обе в процентах. Источник — расчёт по тестовым записям NHANES.")

def article():
    d,a=blank("1_*docx")
    for idx,t in [(127,"УДК 004.032.26"),(128,TITLE.upper()),(130,"Сидоров Сергей"),(135,"Национальный исследовательский университет «Высшая школа экономики» в Перми,"),(137,"614070, Россия, г. Пермь, ул. Студенческая, 38"),(139,ABSTRACT),(140,"Ключевые слова: коронарная болезнь, нейронные сети, временная валидация, NHANES, метод замораживания.")]:
        copytext(d,a[idx],t)
    for i,(h,short,_) in enumerate(SECTIONS):
        if not short:
            continue
        p=copytext(d,a[148],h)
        p.paragraph_format.keep_with_next=True
        for t in short:
            copytext(d,a[142],t.replace("{freeze}","2"))
        displays(d,i,True)
    copytext(d,a[179],"Библиографический список")
    for j,t in enumerate(REFS[:4],1):
        copytext(d,a[142],f"{j}. {t}")
    d.save(ROOT/"Статья.docx")

def report():
    d,a=blank("*предыдущ*docx")
    for i in range(19):
        if i==6:
            continue
        if i in (5,7,9):
            copytext(d,a[i],{5:"Отчёт по самостоятельной работе",7:TITLE,9:"Работу выполнил\nСидоров Сергей\nГруппа РИС-24-1-1"}[i])
        else:
            d._element.body.insert(-1,deepcopy(a[i]._p))
    p=d.add_paragraph()
    fld=OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"),'TOC \\o "1-1" \\h \\z \\u')
    p._p.append(fld)
    for i,(h,short,long) in enumerate(SECTIONS):
        p=d.add_heading(f"{i+1} {h}",1)
        p.paragraph_format.page_break_before=True
        for t in short:
            d.add_paragraph(t.replace("{freeze}","3"))
        if i in (0,1,2,3,4,7,9):
            for t in long:
                d.add_paragraph(t)
        elif i==6:
            for t in long[:2]:
                d.add_paragraph(t)
        displays(d,i,False)
        if i in (5,8):
            for t in long:
                d.add_paragraph(t)
        elif i==6:
            d.add_paragraph(long[-1])
    p=d.add_heading("11 Предварительный эксперимент по клиническим данным",1)
    p.paragraph_format.page_break_before=True
    for text in [
    "Предварительная работа выполнена на 920 записях четырёх центров архива UCI [5]. Там проверялась ангиографическая метка и использовалась максимальная ЧСС при физической нагрузке. В NHANES исход устанавливается по ответу об анамнезе, а пульс измеряется в покое. Эти различия определили решение вести два исследования раздельно.",
    "В пилотном эксперименте один из центров целиком откладывался для проверки, две сети обучались на оставшихся трёх. Добавление стенокардии при нагрузке и изменения сегмента ST к пяти исходным признакам повысило AUC персептрона в Кливленде с 0,793 до 0,849, в Венгрии с 0,757 до 0,842, в Швейцарии с 0,590 до 0,652 и в Лонг-Бич с 0,652 до 0,738.",
    "Практический урок пилота связан с неопределённостью сравнения. В Швейцарии было всего восемь отрицательных меток. Один случай менял специфичность сразу на 12,5 процентного пункта. Поэтому в основном исследовании выбран более крупный источник, заданы одинаковые блоки для всех периодов и сохранены прогнозы каждой модели на уровне записи.",
    "Переносимость оценивалась по разным принципам. Пилот отвечает на вопрос о смене медицинского центра, основное исследование — о смене календарного периода в одной программе обследования. Числа AUC двух экспериментов нельзя использовать для прямого выбора лучшего источника данных."]:
        d.add_paragraph(text)
    p=d.add_heading("12 Воспроизводимость и словарь признаков",1)
    p.paragraph_format.page_break_before=True
    d.add_paragraph("Запуск начинается со скрипта nhanes_data.py. Ключ --download заново загружает оригиналы, а запуск без ключа использует их локальные копии. Скрипт nhanes_study.py обучает модели и сохраняет прогнозы, интервалы и индивидуальные кривые, усреднённые по возрастным группам. Скрипт nhanes_figures.py строит рисунки по этим результатам. Все команды приведены в README.md.")
    d.add_paragraph("В таблице ниже приведены имена столбцов аналитического CSV. По коду можно найти описание поля в документации соответствующего модуля CDC и сверить исходное значение записи по SEQN. Вычисляемые входы SBP и DBP объединяют до трёх доступных измерений.")
    names=["Возраст, лет","Мужской пол, 0/1","Доход / порог бедности","Не менее 100 сигарет за жизнь, 0/1","Диагноз диабета, 0/1","Индекс массы тела, кг/м²","Окружность талии, см","Окружность плеча, см","Систолическое давление, мм рт. ст.","Диастолическое давление, мм рт. ст.","Пульс в покое, уд/мин","Общий холестерин, мг/дл","Холестерин ЛПВП, мг/дл","Гликированный гемоглобин, %","Лейкоциты, тыс./мкл","Эритроциты, млн/мкл","Гемоглобин, г/дл","Гематокрит, %","Средний объём эритроцита, фл","Ширина распределения эритроцитов, %","Тромбоциты, тыс./мкл","Лимфоциты, %","Сегментоядерные нейтрофилы, %"]
    e=pd.read_csv(OUT/"eda.csv")
    table(d,"Таблица 5. Состав аналитического набора и пропуски",["Столбец","Смысл и единицы","Пропусков"],[[r.feature,label,int(r.missing)] for r,label in zip(e.itertuples(),names,strict=True)])
    p=d.add_heading("13 Список источников",1)
    p.paragraph_format.page_break_before=True
    for j,t in enumerate(REFS,1):
        d.add_paragraph(f"{j}. {t}")
    d.save(ROOT/"Самостоятельная работа.docx")

if __name__=="__main__":
    article()
    report()
