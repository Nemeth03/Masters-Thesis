
Každá odlišná lema slova je jeden uzol. Ak používateľ zahrnie interpunkciu, uzlami sú aj vybrané interpunkčné znamienka. Dva rôzne tokeny spojí hrana, ak sa v spracovanom texte aspoň raz objavia bezprostredne za sebou. Hrany sú neorientované, bez váh a bez slučiek. Opakovaný výskyt tej istej dvojice jej hranu iba potvrdí.

### Zipfov model

Tokeny sa zoradia podľa počtu výskytov. Najčastejší má poradie 1 a ideálny Zipfov model priraďuje druhému približne polovicu jeho početnosti. Model opisuje frekvencie tokenov a slúži ako referenčné rozdelenie.

Pre poradie $r=1,\ldots,N$ je očakávaná početnosť $\widehat f(r)=T\,r^{-\alpha}/\sum_{j=1}^{N}j^{-\alpha}$. Ideálny model v aplikácii má $\alpha=1$. Pre reálny text sa $\alpha$ odhaduje ako záporný sklon regresie $\log f(r)$ na $\log r$.

### Erdősov–Rényiho model

Aplikácia ponechá rovnaký počet uzlov a hrán ako v reálnej sieti a náhodne rozhodne, ktoré dvojice budú spojené. Ide o jednorazové vytvorenie grafu s pevnou veľkosťou. [NetworkX – gnm_random_graph](https://networkx.org/documentation/stable/reference/generated/networkx.generators.random_graphs.gnm_random_graph.html)

V modeli $G(N,M)$ sa rovnomerne vyberie $M$ rôznych hrán z $\binom N2$ možných dvojíc uzlov. Každý graf tejto veľkosti má pravdepodobnosť $1/\binom{\binom N2}{M}$.

### Wattsov–Strogatzov model

Uzly sa rozložia do kruhu a spoja s najbližšími susedmi. Niektorým hranám sa zmení jeden koniec, čím vzniknú skratky medzi vzdialenejšími časťami kruhu. Počet uzlov a hrán je počas prepájania pevný. [NetworkX – watts_strogatz_graph](https://networkx.org/documentation/stable/reference/generated/networkx.generators.random_graphs.watts_strogatz_graph.html)

Každý uzol má na začiatku $k/2$ susedov na každej strane kruhu. Pri spracovaní každej pôvodnej hrany sa jej jeden koniec s pravdepodobnosťou $p$ presmeruje na náhodný prípustný uzol. Aplikácia používa $p=0{,}1$ a volí párne $k$ približne rovné priemernému stupňu reálnej siete.

### Barabásiho–Albertov model (BA)

Sieť rastie pridávaním uzlov. Každý nový uzol dostane $m$ hrán a pri výbere ich koncov majú výhodu už dobre prepojené uzly. [NetworkX – barabasi_albert_graph](https://networkx.org/documentation/stable/reference/generated/networkx.generators.random_graphs.barabasi_albert_graph.html)

Pri preferenčnom výbere je váha existujúceho uzla $v$ rovná $k_v$. Pri jednotlivom ťahu z množiny prípustných uzlov $S$ je pravdepodobnosť výberu $\Pr(v)=k_v/\sum_{u\in S} k_u$. Nový uzol sa pripája k $m$ rôznym uzlom. V aplikácii sa $m$ odvodí zaokrúhlením $M/N$ a upraví sa na rozsah od 1 do $N-1$.

### Rozšírený BA model s uzatváraním trojuholníkov

Nový uzol sa pripojí jednou hranou podľa pravidla BA. Aplikácia zároveň pridáva hrany medzi existujúcimi uzlami. Pri niektorých skúsi spojiť dvojicu so spoločným susedom a uzavrieť tak trojuholník.

Rast sa začína jedným uzlom. Po $j$ prírastkoch sa graf doplní na $\min\bigl(j+\operatorname{round}(Rj/(N-1)),\binom{j+1}{2}\bigr)$ hrán, kde $R=M-(N-1)$. Pri každej dodatočnej hrane sa s pravdepodobnosťou $p$ skúsi uzavretie trojuholníka. Náhodne sa vyberie stredový uzol a dvaja jeho nespojení susedia sa môžu spojiť. Ak sa to nepodarí do 32 pokusov alebo sa použije bežné pravidlo, jeden koniec hrany sa vyberie rovnomerne a druhý s váhou podľa stupňa, spomedzi prípustných dvojíc. Výsledok má presne $N$ uzlov a $M$ hrán.

### Dorogovtsevov–Goltsevov–Mendesov model (DGM)

Model začne trojuholníkom. V každom kole dostane každá existujúca hrana nový uzol, ktorý sa spojí s oboma jej koncami. Pôvodná hrana zostane, takže spolu vytvoria ďalší trojuholník. Rast je deterministický.

Pri počiatočnom kole $s=0$ platí $M_s=3^{s+1}$ a $N_s=(3^{s+1}+3)/2$. Teoretický exponent stupňového rozdelenia je $\gamma=1+\ln 3/\ln 2\approx2{,}585$. Aplikácia vyberie kolo s počtom uzlov najbližším k reálnej sieti.

### Holmeho–Kimov model

Podobne ako pri BA pribúdajú uzly, ktoré sa prednostne pripájajú k dobre prepojeným uzlom. Ďalšie spojenie nového uzla môže smerovať k susedovi práve vybraného uzla. Tak vzniká trojuholník zahŕňajúci nový uzol. [NetworkX – powerlaw_cluster_graph](https://networkx.org/documentation/stable/reference/generated/networkx.generators.random_graphs.powerlaw_cluster_graph.html)

Nový uzol pridá $m$ hrán. Preferenčný výber používa váhy $k_v$. Po takomto výbere sa pre ďalšiu hranu s pravdepodobnosťou $p$ skúsi pripojenie k prípustnému susedovi vybraného uzla. Ak to nie je možné, pokračuje sa preferenčným výberom. Aplikácia používa $p=0{,}85$ a odvodzuje $m$ z $M/N$ rovnako ako pri BA.

### Lokálne opätovné použitie slov (Local Reuse)

Model vytvára postupnosť tokenov od začiatku. Buď zavedie nový token, alebo vyberie už použitý. Pri opätovnom použití niekedy uprednostní tokeny, ktoré už susedili s predchádzajúcim tokenom. Z dvojice, ktorá sa opakuje, ďalšia hrana nevznikne.

Po $t$ vygenerovaných tokenoch je pravdepodobnosť zavedenia nového tokenu $p_t=a\,t^{-\beta}$. Inak sa s pravdepodobnosťou $q$ vyberá zo susedov posledného tokenu a s pravdepodobnosťou $1-q$ zo všetkých použitých tokenov. V množine kandidátov $S$ má token $v$ pravdepodobnosť $f_t(v)/\sum_{u\in S} f_t(u)$, kde $f_t(v)$ je jeho doterajšia početnosť. Pri prázdnom okolí sa vyberá zo všetkých tokenov. Aplikácia odhadne $a,\beta$ podľa prvých výskytov v texte a $q$ vyberie podľa zhody exponentu $\gamma$, zhlukovania a priemerného stupňa. Simulácia má rovnaký počet tokenov ako vstup. Počty uzlov a hrán vyplynú zo simulácie.

### Analýza vývoja exponentu (Growth Gamma)

Aplikácia spracúva text postupne a sleduje, ako sa mení odhad exponentu stupňového rozdelenia. Výsledok zobrazuje voči počtu uzlov v danom štádiu.

Pre $i=1,\ldots,100$ sa vytvorí kontrolný bod $t_i=\max(1,\operatorname{round}(Ti/100))$. Duplicitné body sa zlúčia. V každom bode sa z uzlov so stupňom $k\geq k_{\min}$ odhadne exponent vzťahu $P(k)\propto k^{-\gamma}$. Aplikácia z prípustných hodnôt $k_{\min}$ vyberá tú s najmenšou približnou KS vzdialenosťou a vyžaduje aspoň 50 uzlov v chvoste. Exponent $\gamma$ teda opisuje vybraný chvost stupňového rozdelenia, zatiaľ čo Zipfov exponent $\alpha$ opisuje početnosť tokenov podľa poradia.
