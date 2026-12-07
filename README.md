# Model distribúcie interpunkčných znamienok v rôznych textoch

Repozitár obsahuje text diplomovej práce a desktopovú aplikáciu na analýzu pozičných slovných sietí s interpunkciou aj bez nej. Aplikácia spracuje vstupný text pomocou UDPipe a porovná vlastnosti výslednej siete s referenčnými a vlastnými modelmi.

[Text diplomovej práce (PDF)](Text/src/main.pdf)

## Spustenie

Potrebuješ Python 3 a prostredie s grafickým rozhraním.

```bash
git clone https://github.com/Nemeth03/Masters-Thesis.git
cd Masters-Thesis
python -m pip install wxPython matplotlib numpy networkx scipy ufal.udpipe
python Code/mainApp_network_analyses.py
```

Ak je Python v systéme dostupný pod príkazom `python3`, použi ho v oboch príkazoch namiesto `python`. Jazykové modely UDPipe pre angličtinu, nemčinu a slovenčinu sú súčasťou repozitára v priečinku [`Code/`](Code), vedľa skriptu.

## Použitie

1. Cez **Select File** otvor textový súbor `.txt` v kódovaní UTF-8 a v **Select Language** vyber jazyk textu.
2. Vyber interpunkčné znamienka, ktoré chceš zahrnúť. Voľba **Compare With/Without Punctuation** porovná sieť s vybranými znamienkami so sieťou bez interpunkcie.
3. Voliteľne nastav **Shuffle** na **Sentences** (premiešanie viet) alebo **Words** (premiešanie spracovaných tokenov). Predvolený **Seed** je `42`.
4. Spusť vybranú analýzu. Číselné výsledky sa zobrazia v protokole aplikácie a grafy v samostatných oknách.


## Ako analýza funguje

UDPipe text tokenizuje a lematizuje. Každý typ tokenu tvorí uzol siete. Neorientovaná hrana spája dva rôzne tokeny, ak v spracovanom texte aspoň raz nasledovali bezprostredne za sebou.

- **Štatistiky siete**
- **Referenčné modely**
- **Extended BA**
- **Local Reuse**