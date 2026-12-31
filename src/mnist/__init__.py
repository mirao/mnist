import os
from pathlib import Path

# Kde se bude počítat: "cpu" = procesor.
# Pro přepnutí na grafickou kartu NVIDIA stačí přepsat na "cuda", nic dalšího se měnit nemusí.
DEVICE = "cpu"
if DEVICE == "cpu":
    # Skryje grafickou kartu před PyTorchem. Bez toho si na ní optimizer otevře spojení, i když se počítá
    # na procesoru. Musí to být před "import torch", později už by to nemuselo zabrat.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from PIL import Image, ImageOps, ImageStat
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def show(image: torch.Tensor) -> None:
    # Vykreslí obrázek do terminálu: čím světlejší pixel, tím hustší znak
    for row in image[0]:
        print("".join(" .:*#"[int(pixel * 4)] * 2 for pixel in row))


def load_own_digit(path: Path) -> torch.Tensor:
    # Upraví vlastní obrázek tak, aby vypadal jako obrázky v MNIST (bílá číslice na černém pozadí).
    # Síť jiné obrázky nezná, takže malou číslici v rohu nebo tenkou čáru by nepoznala.
    image = Image.open(path).convert("L")  # "L" = odstíny šedi, jedno číslo 0 až 255 na pixel
    # Když je obrázek převážně světlý, jde o tmavou číslici na světlém pozadí, tak barvy obrátí
    if ImageStat.Stat(image).mean[0] > 127:
        image = ImageOps.invert(image)
    image = image.crop(image.getbbox())  # vyřízne jen číslici, černé okolí zahodí

    # Zesílí čáru, jinak by při zmenšení skoro zmizela. Počítá s tenkou čarou, tlustou by mohl slít.
    radius = max(image.size) // 24
    image = ImageOps.expand(image, border=radius)  # přidá černý okraj, aby čára měla kam zesílit
    # Každý pixel nahradí nejsvětlejším pixelem z okolí, takže se bílá rozšíří o radius pixelů na každou stranu.
    # Nejdřív svisle, pak vodorovně: výsledek je stejný jako najednou, ale u velkých obrázků mnohem rychlejší.
    pixels = transforms.functional.to_tensor(image)
    pixels = nn.functional.max_pool2d(pixels, (2 * radius + 1, 1), stride=1, padding=(radius, 0))
    pixels = nn.functional.max_pool2d(pixels, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    image = transforms.functional.to_pil_image(pixels)

    # Zmenší číslici na 20 pixelů a dá ji doprostřed černého čtverce 28×28
    image = ImageOps.contain(image, (20, 20), Image.Resampling.BOX)
    image = ImageOps.pad(image, (20, 20))
    image = ImageOps.expand(image, border=4)
    digit = transforms.functional.to_tensor(image)  # tensor (1, 28, 28) s čísly 0 až 1

    # MNIST nemá uprostřed okraje číslice, ale její těžiště: průměrnou polohu bílých pixelů.
    # Třeba sedmička má většinu bílé nahoře, takže se musí posunout dolů, jinak ji síť nepozná.
    positions = torch.arange(28)  # čísla řádků a sloupců 0 až 27
    total = digit.sum()  # kolik je v obrázku bílé celkem
    center_y = (digit[0].sum(dim=1) * positions).sum() / total  # těžiště svisle (číslo řádku)
    center_x = (digit[0].sum(dim=0) * positions).sum() / total  # těžiště vodorovně (číslo sloupce)
    # Posune obrázek o celé pixely tak, aby těžiště bylo na pozici 14, tedy uprostřed
    shift = (round(14 - center_y.item()), round(14 - center_x.item()))
    return transforms.functional.affine(digit, angle=0, translate=[shift[1], shift[0]], scale=1, shear=[0.0])


def main() -> None:
    # Převede obrázek na tensor: vícerozměrné pole čísel 0 (černá) až 1 (bílá)
    to_tensor = transforms.ToTensor()

    # Na train se model učí, na test se pak ověří, co se opravdu naučil
    train = datasets.MNIST("data", train=True, download=True, transform=to_tensor)
    test = datasets.MNIST("data", train=False, download=True, transform=to_tensor)
    print(f"trénovacích obrázků: {len(train)}, testovacích: {len(test)}")

    # train[0] je první obrázek v sadě (indexuje se od nuly). Je to vždy pětka, pořadí v souboru je pevné.
    # Každá položka je dvojice: x = obrázek, y = správná číslice.
    # Číslici y tu nic nerozpoznává, je uložená v datasetu, kde ji k obrázku přiřadili lidé.
    x, y = train[0]
    print(f"tvar obrázku: {tuple(x.shape)}, správná číslice: {y}")

    show(x)

    device = DEVICE  # kde se počítá, nastavuje se na začátku souboru

    # --- MODEL ---
    # Síť je řada vrstev, výstup jedné je vstupem další. Na začátku má náhodné váhy, takže jen hádá.
    model = nn.Sequential(
        nn.Flatten(),  # tabulku 28×28 rozloží do jedné řady 784 čísel
        nn.Linear(784, 128),  # 128 neuronů, každý spočítá vážený součet všech 784 pixelů
        nn.ReLU(),  # záporná čísla změní na 0; bez toho by se dvě vrstvy Linear chovaly jako jedna
        nn.Linear(128, 10),  # 10 výstupů = skóre pro číslice 0 až 9, nejvyšší skóre je tip sítě
    ).to(device)  # umístí váhy tam, kde se počítá (u GPU do paměti karty)
    # Váhy jsou čísla, která se tréninkem mění. Nic jiného se síť "neučí".
    print(f"počet vah: {sum(p.numel() for p in model.parameters())}")

    # --- TRÉNINK ---
    # Natrénované váhy se ukládají do souboru, takže se trénuje jen při prvním spuštění.
    # Po změně sítě nebo tréninku (neurony, ReLU, epochy...) soubor smaž, jinak se použijí staré váhy.
    weights_path = Path("data/model.pt")
    if weights_path.exists():
        # Náhodné počáteční váhy přepíše uloženými. map_location = kam je načíst (CPU nebo GPU).
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"váhy načtené z {weights_path}, trénink přeskočen")
    else:
        # Chyba (loss): jedno číslo, které říká, jak moc se síť plete. 0 = vždy správně a s jistotou.
        loss_fn = nn.CrossEntropyLoss()
        # Optimizer upravuje váhy tak, aby chyba klesala. Adam je běžně používaná varianta.
        optimizer = optim.Adam(model.parameters())
        # Dává obrázky po dávkách 64 kusů, v každé epoše v jiném náhodném pořadí
        batches = DataLoader(train, batch_size=64, shuffle=True)

        # Epocha = jeden průchod všemi 60 000 obrázky
        for epoch in range(5):
            total_loss = 0.0
            # images = 64 obrázků, labels = 64 správných číslic k nim (z datasetu)
            for images, labels in batches:
                # Obrázky se načítají v běžné paměti (RAM). Musí být na stejném místě jako váhy, jinak výpočet skončí chybou.
                images, labels = images.to(device), labels.to(device)
                scores = model(images)  # 1. síť tipne: 10 skóre pro každý obrázek
                loss = loss_fn(scores, labels)  # 2. porovná tipy se správnými číslicemi
                optimizer.zero_grad()  # 3. zapomene výpočty z minulé dávky
                loss.backward()  # 4. zjistí, jak která váha k chybě přispěla (backpropagation)
                optimizer.step()  # 5. každou váhu o kousek posune směrem k menší chybě
                total_loss += loss.item()  # .item() udělá z tensoru obyčejné číslo
            print(f"epocha {epoch + 1} ({next(model.parameters()).device}), průměrná chyba: {total_loss / len(batches):.3f}")

        # state_dict() = všechny váhy sítě. Samotná síť (vrstvy) se neukládá, ta je popsaná v kódu výše.
        torch.save(model.state_dict(), weights_path)
        print(f"váhy uložené do {weights_path}")

    # --- INFERENCE ---
    # Síť už se neučí, jen tipuje. Dostane 10 000 testovacích obrázků, které při tréninku nikdy neviděla.
    model.eval()  # přepne síť z tréninku na používání (u téhle sítě nic nemění, ale je to dobrý zvyk)
    correct = 0
    with torch.no_grad():  # váhy se nebudou upravovat, takže není potřeba počítat podklady pro backward()
        for images, labels in DataLoader(test, batch_size=1000):
            images, labels = images.to(device), labels.to(device)
            # argmax(1) = pozice nejvyššího z 10 skóre u každého obrázku, a ta pozice je přímo tipovaná číslice
            guesses = model(images).argmax(1)
            correct += (guesses == labels).sum().item()  # kolik tipů z dávky souhlasí se správnou číslicí
    print(f"přesnost na testovacích obrázcích: {correct / len(test):.1%} ({len(test) - correct} chyb)")

    # --- VLASTNÍ ČÍSLICE ---
    own_path = Path("data/moje.png")
    if own_path.exists():
        own = load_own_digit(own_path)
        show(own)  # takhle číslici vidí síť
        # Totéž uloží i jako obrázek pro porovnání s originálem. Síť dostává 28×28 pixelů, do souboru se
        # každý pixel zvětší na čtvereček 20×20 (NEAREST = bez rozmazání), aby byly jednotlivé pixely vidět.
        transformed_path = Path("data/moje-transformovana.png")
        transforms.functional.to_pil_image(own).resize((560, 560), Image.Resampling.NEAREST).save(transformed_path)
        print(f"upravená číslice uložená do {transformed_path}")
        with torch.no_grad():
            # unsqueeze(0) udělá z jednoho obrázku dávku o jednom kusu, protože síť čeká vždy dávku.
            # softmax převede 10 skóre na podíly, které dají dohromady 100 %.
            shares = model(own.unsqueeze(0).to(device)).softmax(1)[0]
        # topk(3) = tři nejvyšší podíly a jejich pozice, tedy číslice
        top = shares.topk(3)
        for share, digit in zip(top.values, top.indices):
            print(f"vlastní číslice: {digit.item()} na {share.item():.0%}")
