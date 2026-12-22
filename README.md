\# Wildlife Detector — детектор диких тварин на основі YOLO26n



Курсова робота: донавчання YOLO26n для детекції 17 видів диких тварин із Gradio-інтерфейсом.



\*\*Автор:\*\* Кривошея Костянтин, \[група]  

\*\*Керівник:\*\* \[ПІБ викладача]  

\*\*Рік:\*\* 2026



\## Результати



| Метод | mAP50 | mAP50-95 |

|---|---|---|

| Baseline (zero-shot YOLO26n, COCO) | 0.097 | 0.077 |

| \*\*YOLO26n донавчена (v3)\*\* | \*\*0.876\*\* | \*\*0.617\*\* |



\- Датасет: 17 класів, \~10 400 train / 1 250 valid (8 джерел Roboflow Universe)

\- Навчання: 14 епох, 2.46 год на RTX 4060 Laptop (8 ГБ VRAM)

\- Інференс: \~4.2 мс/фото (imgsz=800)

\- Класи: Bear, Buffalo, Camel, Cat, Cow, Deer, Dog, Donkey, Elephant, Leopard, Lion, Tiger, Bird, Fox, Snake, Wild\_Boar, Wolf



\## Структура репозиторію



\- `merge\_datasets.py` — об'єднання 8 датасетів у `dataset\_merged` (17 класів)

\- `rebalance.py` — балансування класів (`bird`, `snake`)

\- `train\_v3.py`, `train\_final\_repro.py` — донавчання v3 (з `seed=42` для відтворюваності)

\- `baseline\_zeroshot.py` — оцінка базової лінії (zero-shot COCO)

\- `app.py` — Gradio-меню

\- `env\_info.py` — вивід версій середовища й GPU

\- `models/best.pt` — фінальні ваги v3 (5.5 МБ)

\- `figures/` — графіки, confusion matrix, приклади передбачень

\- `docs/` — пояснювальна записка та презентація (`.docx`/`.pptx`/`.pdf`)

\- `requirements.txt` — зафіксовані версії бібліотек



\## Як відтворити



```powershell

python -m venv venv

.\\venv\\Scripts\\Activate.ps1

pip install -r requirements.txt



python merge\_datasets.py

python rebalance.py

python train\_final\_repro.py

yolo val model=runs\\detect\\runs\\wildlife\_v3\_fox\\weights\\best.pt data=dataset\_merged\\data.yaml imgsz=800 batch=4

python baseline\_zeroshot.py

python app.py

