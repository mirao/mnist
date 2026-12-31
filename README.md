# MNIST

Výukový projekt: malá neuronová síť v PyTorchi, která rozpoznává ručně psané číslice.

## Spuštění

```bash
uv run mnist
```

Při prvním spuštění se stáhnou data, síť se natrénuje a váhy se uloží do `data/model.pt`. Při dalších spuštěních se váhy jen načtou a trénink se přeskočí.

## Nové natrénování

Po změně sítě nebo tréninku (počet neuronů, ReLU, epochy...) je potřeba uložené váhy smazat, jinak se použijí staré:

```bash
rm data/model.pt
```

## Vlastní číslice

Nakresli číslici tenkou čarou na jednobarevné pozadí (bílou na černé nebo černou na bílé) a ulož ji jako `data/moje.png`. Velikost ani umístění nevadí, kód si obrázek upraví. Znovu trénovat není potřeba.

Upravený obrázek, tak jak ho vidí síť, se při každém spuštění uloží do `data/moje-transformovana.png` (zvětšený, aby byly vidět jednotlivé pixely).

## Ukázky dat

Prvních 100 číslic z každé sady: [trénovací](docs/ukazka-train.png), [testovací](docs/ukazka-test.png).
