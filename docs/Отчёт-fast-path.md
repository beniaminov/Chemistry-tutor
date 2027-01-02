# Отчёт оценки детерминированного fast-path

Дата запуска: 2027-01-02. Набор: `tests/data/fast_path_questions.json`.

Оценка выполняется без embeddings, Qdrant, reranker и LLM: проверяются ответы fast-path, движок, страницы учебника и книги Зоммера, пояснение и корректность отказов (переход в RAG).

## Сводка

| Показатель | Значение |
|---|---|
| Всего вопросов | 39 |
| Пройдено полностью | 39 / 39 |
| Ответы: корректный ответ | 29 / 29 |
| Отказы fast-path: корректный переход в RAG | 10 / 10 |
| Ложные срабатывания на вопросах-отказах | 0 |
| Движок | 29 / 29 |
| Страницы учебника | 29 / 29 |
| Страницы книги Зоммера | 29 / 29 |
| Пояснение | 3 / 3 |
| Суммарное время fast-path | 23868.9 мс |

## По категориям

| Категория | Пройдено | Всего |
|---|---|---|
| base_preparation | 5 | 5 |
| calculation | 2 | 2 |
| formula_classification | 4 | 4 |
| ontology_fact | 1 | 1 |
| out_of_rules_reaction | 1 | 1 |
| out_of_rules_synthesis | 3 | 3 |
| out_of_rules_valence | 1 | 1 |
| outside_ontology | 2 | 2 |
| outside_program | 1 | 1 |
| reaction_prediction | 4 | 4 |
| rule_inference | 4 | 4 |
| stoichiometry | 1 | 1 |
| synthesis | 7 | 7 |
| unsupported_ion | 1 | 1 |
| unsupported_structure | 1 | 1 |
| wiki_definition | 1 | 1 |

## Ошибки

Ошибок нет.

## Проверенные случаи

| id | Категория | Вопрос | Результат | Движок | Страницы |
|---|---|---|---|---|---|
| fp01 | formula_classification | К какому классу относится H2SO4? | OK | formula_classification_fast_path | учебник [75], Зоммер [15] |
| fp02 | formula_classification | К какому классу относится SO3? | OK | formula_classification_fast_path | учебник [102], Зоммер [15] |
| fp03 | formula_classification | К какому классу относится H²SO₄? | OK | formula_classification_fast_path | учебник [75], Зоммер [15] |
| fp04 | formula_classification | Является ли CO2 кислотным оксидом? | OK | formula_classification_fast_path | учебник [102], Зоммер [15] |
| fp05 | reaction_prediction | Напишите уравнение реакции SO3 с H2O | OK | reaction_prediction_fast_path | учебник [91], Зоммер [] |
| fp06 | reaction_prediction | Напишите уравнение реакции между H2SO4 и NaOH | OK | reaction_prediction_fast_path | учебник [106], Зоммер [] |
| fp07 | reaction_prediction | Напишите уравнение реакции CO2 с Ca(OH)2 | OK | reaction_prediction_fast_path | учебник [107], Зоммер [] |
| fp08 | reaction_prediction | Напишите уравнение реакции CuSO4 с KOH | OK | reaction_prediction_fast_path | учебник [107], Зоммер [] |
| fp09 | synthesis | Напиши реакцию получения серной кислоты из серы, кислорода и воды? | OK | synthesis_fast_path | учебник [91], Зоммер [160, 161, 251] |
| fp10 | synthesis | Получение угольной кислоты из углекислого газа и воды | OK | synthesis_fast_path | учебник [91], Зоммер [] |
| fp11 | calculation | Чему равна молярная масса H2SO4? | OK | calculation_fast_path | учебник [82], Зоммер [] |
| fp12 | calculation | Какой объём занимают 2 моль CO2 при нормальных условиях? | OK | calculation_fast_path | учебник [84], Зоммер [] |
| fp13 | stoichiometry | Какая масса Na2SO4 образуется при взаимодействии 8 г NaOH с H2SO4? | OK | calculation_fast_path | учебник [82, 84, 106], Зоммер [] |
| fp14 | rule_inference | Какой тип химической связи в NaCl? | OK | rule_fast_path | учебник [], Зоммер [57] |
| fp15 | rule_inference | Определите степень окисления серы в H2SO4 | OK | rule_fast_path | учебник [], Зоммер [60] |
| fp16 | rule_inference | Какова валентность кислорода в воде? | OK | rule_fast_path | учебник [], Зоммер [59] |
| fp17 | rule_inference | Какой заряд иона натрия? | OK | rule_fast_path | учебник [], Зоммер [60] |
| fp18 | wiki_definition | Что такое атом? | OK | wiki_definition_fast_path | учебник [133], Зоммер [28] |
| fp19 | ontology_fact | Чему равен атомный номер кальция? | OK | ontology_fast_path | учебник [], Зоммер [41] |
| fp20 | synthesis | Показать формулы получения фосфорной кислоты из фосфора? | OK | synthesis_fast_path | учебник [51, 91], Зоммер [] |
| fp21 | synthesis | Получение серной кислоты? | OK | synthesis_fast_path | учебник [91], Зоммер [160, 161, 251] |
| fp22 | synthesis | Получение соляной кислоты из хлора? Показать формулы. | OK | synthesis_fast_path | учебник [77, 110], Зоммер [] |
| fp23 | synthesis | Получение хлороводорода из водорода и хлора | OK | synthesis_fast_path | учебник [77, 110], Зоммер [] |
| fp24 | base_preparation | Существует ли  основания, содержащее медь? Как они получаются. Показать формулы получения оснований. | OK | base_preparation_fast_path | учебник [92, 106, 107], Зоммер [] |
| fp25 | base_preparation | Существует ли основание, содержащее медь? | OK | base_preparation_fast_path | учебник [92, 106], Зоммер [] |
| fp26 | base_preparation | Как получают основания? | OK | base_preparation_fast_path | учебник [107], Зоммер [] |
| fp27 | synthesis | Показать формулы получения гашёной извести из негашёной? | OK | synthesis_fast_path | учебник [91], Зоммер [] |
| fp28 | base_preparation | Как получить гидроксид меди(II)? | OK | base_preparation_fast_path | учебник [92, 106, 107], Зоммер [] |
| fp29 | base_preparation | Как получить гидроксид меди(II) из оксида меди(II) и воды | OK | base_preparation_fast_path | учебник [92, 102, 106, 107], Зоммер [] |
| fb09 | outside_ontology | Существует ли вещество, содержащее медь? Показать формулы. | OK | fallback | — |
| fb10 | out_of_rules_synthesis | Получение гашёной извести из железа | OK | fallback | — |
| fb01 | unsupported_structure | Опишите строение атома. | OK | fallback | — |
| fb02 | out_of_rules_valence | Какова валентность кислорода в H2SO4? | OK | fallback | — |
| fb03 | out_of_rules_reaction | Напишите уравнение реакции между Fe и Cl2 | OK | fallback | — |
| fb04 | out_of_rules_synthesis | Получение фосфорной кислоты из железа | OK | fallback | — |
| fb05 | out_of_rules_synthesis | Напиши реакцию получения серной кислоты из железа и воды | OK | fallback | — |
| fb06 | unsupported_ion | Какой заряд иона SO4? | OK | fallback | — |
| fb07 | outside_program | Какой цвет имеет раствор CuSO4? | OK | fallback | — |
| fb08 | outside_ontology | Что такое фотосинтез? | OK | fallback | — |
