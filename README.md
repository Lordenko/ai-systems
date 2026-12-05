# ai-systems

Лабораторні роботи з дисципліни «Системи штучного інтелекту» (Житомирська політехніка).

| № | Тема | Матеріали |
|---|---|---|
| 1 | Colab, бібліотеки, лінійна регресія | [ноутбук](lab1/linear_models_lab.ipynb) |
| 2 | EDA, baseline, нейромережа | [ноутбук](lab2/nn_task.ipynb), [результати](lab2/results.csv) |
| 3 | Токенізація та трансформери | [демо-ноутбук](lab3/transformers_demo.ipynb), [завдання](lab3/transformers_task.ipynb), [результати](lab3/results.csv) |
| 4 | Локальний запуск і квантизація | [демо-ноутбук зі звітом](lab4/local_models_demo.ipynb), [застосунок «Картки з конспекту»](lab4/app/README.md), [заміри](lab4/bench_results.csv), [демонстрація](lab4/demo/) |
| 5 | Донавчання моделей: нова голова, шаблони розмови, SFT з LoRA і QLoRA | демо: [BERT з новою головою](lab5/01_bert_head.ipynb), [шаблони розмови](lab5/02_chat_templates.ipynb), [SFT і LoRA](lab5/03_sft_lora.ipynb); [власне донавчання «витрати → JSON»](lab5/ft_project.ipynb), [адаптер на Hugging Face](https://huggingface.co/Lordenko/qwen3-1.7b-expenses-uk-lora) |
| 6 | Генерація, доповнена пошуком (RAG) | демо: [ембединги](lab6/01_embeddings.ipynb), [RAG без фреймворків](lab6/02_rag_from_scratch.ipynb), [LangChain і оцінювання](lab6/03_rag_langchain_eval.ipynb); [власна RAG-система за матеріалами курсу зі звітом](lab6/rag_project.ipynb) (корпус завантажується з [сайту курсу](https://fantkolja.github.io/ai-systems-lectures/llms-full.txt)) |

Ноутбуки запускалися в Google Colab (GPU T4). Заміри й застосунок Лаб. 4 — локально (Ollama, RTX 3050 Ti 4 ГБ).
