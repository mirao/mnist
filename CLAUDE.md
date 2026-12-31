# MNIST – výukový projekt

Cíl: pochopit základy deep learningu (trénink a inference) na rozpoznávání číslic v PyTorchi.

## Jak se mnou pracovat
- Komunikuj česky.
- Kód píšu a spouštím já. Vysvětluj, kontroluj, napovídej, ale nepiš hotové řešení, dokud si o něj neřeknu.
- Python moc nepíšu, znám TypeScript.
- Postupuj po malých krocích: data → model → trénink → inference.

## Technika
- Projekt spravuje `uv` (`uv add torch torchvision`, `uv run mnist`), Python 3.14. Kód je v `src/mnist/__init__.py`.
- Počítat se dá na CPU i na grafické kartě (RTX 4060), obojí je v pořádku. Přepínač `DEVICE` je na začátku `src/mnist/__init__.py`, výchozí je `cpu`.
- Model: Flatten → Linear(784, 128) → ReLU → Linear(128, 10), Adam, CrossEntropyLoss, 5 epoch. Očekávaná přesnost je asi 97–98 %.

## Pokusy, až to poběží
1. Odebrat ReLU a porovnat přesnost.
2. Změnit 128 neuronů na 8 a na 512.
3. Rozpoznat vlastní nakreslenou číslici (bílá na černém, 28×28 px, vycentrovaná).

Další krok: malý hotový jazykový model přes Hugging Face Transformers.
