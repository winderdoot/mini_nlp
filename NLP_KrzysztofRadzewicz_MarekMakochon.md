# Wstęp
Temat przewodni: Podsumowywanie i wyciąganie słów kluczowych z artykułów naukowych

Podzieliliśmy nasz temat na dwie części, aby móc pracować bardziej niezależnie:
Marek Makochon: Model podsumowujący treść artykułu do krótkiego opisu.
Krzysztof Radzewicz: Model wyciągający z abstraktu słowa i frazy kluczowe.

Następnie połączyliśmy oba nasze modele: Wyjście jednego modelu podłączyliśmy do wejścia drugiego modelu.
## Model artykuł -> abstrakt
Część ta polega na podsumowaniu tekstu artykułu do tekstu o długości typowej dla abstraktu. Rozwiązanie tutaj opiera się na gotowych modelach językowych używanych do podsumowywania tekstu.
## Model abstrakt -> frazy kluczowe
Część ta polega na odnalezieniu w tekście takich sformułowań, które najlepiej oddają jego sens i mogą służyć jako jego skrótowe podsumowanie.
Nasze rozwiązanie jest bardzo proste i opiera się na użyciu model językowych kodujących frazy do wektorów aby porównywać ich bliskość semantyczną.

# Modele i dane
## Część artykuł -> abstrakt
Jako miary do testowania modeli używaliśmy [ROUGE](https://github.com/huggingface/evaluate/blob/main/metrics/rouge/rouge.py), konkretnie ROUGE-1, ROUGE-2 i ROUGE-L oraz ROUGE-Lsum, jako że metryka ta służy głównie do oceny zadań podsumowywania

Testowane były 3 zasadnicze modele:
- [facebook/bart-large-cnn](https://huggingface.co/facebook/bart-large-cnn)
- [google/flan-t5-base](https://huggingface.co/google/flan-t5-base)
- [google/pegasus-xsum](https://huggingface.co/google/pegasus-xsum)

Testowania dokonywaliśmy na zbiorze [`ccdv/arxiv-summarization`](https://huggingface.co/datasets/ccdv/arxiv-summarization) zawierającego teksty artykułów naukowych z dziedziny matematyki, fizyki i pokrewnych wraz z abstraktami tych artykułów. Ze względu na ograniczone zasoby, zarówno czasowe jak i sprzętowe, testowaliśmy większość modeli jedynie na 20 artykułach. Nie jest to najbardziej miarodajna metryka i zapewne testy na większej liczbie artykułów byłyby dużo bardziej miarodajne.

Jako, że używaliśmy modelów operujących na małych wejściach (512/1024 tokeny), to niemożliwe było wprost ztokenizowanie całego tekstu artykułu i wrzucenie w model. Konieczne było bardziej złożone podejście:
1. Tekst wejściowy jest tokenizowany
2. Ztokenizowany tekst jest dzielony na chunki po 800 tokenów, z czego pierwsze 100 tokenów występje również w poprzednim chunku (overlap)(liczby mogą się różnić w zależności od eksperymentu)
3. Każdy chunk jest następnie podsumowywany za pomocą odpowiedniego modelu
4. Podsumowanie wszystkich chunków są łączone a następie wrzucane ponownie do modelu, dzięki czemu dostajemy jeden tekst o długości około 100 tokenów

Takie podejście pozwala na przetworzenie dużo dłuższych tekstów, jednak wciąż może być to zbyt małe. Przykładowo, dla modelu operującego na wejściu do 1024 tokenów, jeśli będziemy chcieli mieć wyjścia na około 100 tokenów, to takie podejście pozwoli nam na przetworzenie około 10000 tokenów. Nie jest to jednak w pełni wystarczające - oto statystyki zbioru danych:

- Average article token length: 10099.30
- Max article token length: 68319
- Min article token length: 980

Oznacza to, że średni artykuł ze zbioru danych jest na granicy możliwości takiego podejścia. Potencjalne sposoby radzenia sobie z tym mogłyby dodać dodatkowy krok do modelu: po złączeniu podsumowania wszystkich chunków jeszcze raz podzielić je na chunki, każdy z nich podsumować, skleić i wrzucić do modelu. Niestety takie podejście nie zostało przeze nas zbadane.
## Część abstrakt -> frazy kluczowe
Do wytrenowania i przetestowania modeli wykorzystaliśmy dwa popularne zbiory danych udostępnione przez **MIDAS Research Laboratory** dostępne na platformie Hugging Face, które są przygotowane właśnie pod takie przypadki. Oba zbiory składają się ze streszczeń artykułów naukowych (w języku angielskim) z dziedziny około informatycznej. Zdecydowaliśmy się na zawężenie tematyki artykułów, aby mieć szansę z zastosowaniem nieco mniejszych modeli.

* **Inspec**: Mniejszy zbiór danych zawierający streszczenia artykułów naukowych (1000 treningowych i 500 testowych) głównie z dziedziny elektroniki i informatyki. Ze względu na mniejszy rozmiar, łatwiej się z nim pracuje i z uwagi na krótszy czas treningu i ewaluacji modelu na danych testowych.

* **KP20k**: Znacznie większy zbiór zawierający 20 tysięcy rekordów testowych (i ponad 500 tysięcy rekordów treningowych) z zakresu informatyki. Pozwala on na sprawdzenie, jak nasz pomysł radzi sobie na dużą skalę oraz jak dobrze model generalizuje wiedzę na bardziej zróżnicowanych tekstach.

Oba zawierają podobny zestaw kolumn, spośród których wykorzystujemy dwie:

* ```document``` - streszczenie artykułu
* ```extractive_keyphrases``` - lista przygotowanych z góry *ekstraktywnych* fraz kluczowych, to znaczy takich obecnych fizycznie w tekście (z poprawką na wycięcie słów nieznaczących).

Proces ekstrakcji dla pojedynczego artykułu jest bardzo prosty i przebiega w następujących krokach:

1. **Generowanie kandydatów:**  
Z dostarczonego streszczenia artykułu wyciągane są n-gramy (frazy od 1 do 6 słów), które stanowią potencjalne słowa kluczowe.
W tym celu możnaby wyciągać po prostu wszystkie podciągi słów ale w ten sposób marnujemy potencjał frazy uwzględniając w niej spójniki, przyimki i tym podobne.
Dlatego wykorzystujemy bibliotekę ```scikit-learn``` do usuwania z fraz słów przystankowych (w języku angielskim).

2. **Kodowanie abstraktu:**  
Cały tekst streszczenia jest zamieniany przez model na jeden gęsty wektor (embedding) reprezentujący jego globalne znaczenie.

3. **Kodowanie kandydatów:**  
Każda z wygenerowanych fraz jest niezależnie zamieniana na swój własny wektor.

4. **Porównanie semantyczne:**  
Obliczane jest podobieństwo cosinusowe pomiędzy wektorem całego streszczenia a wektorami poszczególnych fraz.
W ten sposób otrzymujemy wynik dla każdej frazy, pozostaje jedynie zdecydować które z fraz zaakceptujemy jako nasze słowa kluczowe.
Testowaliśmy zarówno sztywny wybór 10 najlepszych fraz oraz wybór fraz o wyniku lepszym niż pewna wartość **d** (w zakresie (-1, 1)).

Jeśli chodzi o wybór modelu kodującego, zdecydowaliśmy się na SBERT zamiast zwykłego BERT, z uwagi na jego większą praktyczność.
Różnica między nimi polega na sposobie przetwarzania tekstów.
Klasyczny BERT (Cross-Encoder) aby porównać dwa teksty, musi przyjąć je jednocześnie na wejściu jako parę. Oznacza to, że jeśli dla jednego dokumentu mamy 100 potencjalnych fraz kluczowych (w praktyce jest ich o wiele więcej), musielibyśmy uruchomić model BERT aż ponownie dla każdej pary osobno.
Gdyby nasz program miał być zastosowany w prawdziwym życiu np. do wyszukiwania artykułów po słowach kluczowych (nie zaimplementowaliśmy takiego rozwiązania), to przy tysiącach artykułów narzut z ponownego uruchamiania BERT-a byłby marnotrawstwem.

Zdecydowaliśmy się wybrać bazowy model sbert [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

### Zastosowane funkcje kosztu

Sposób, w jaki model uczy się dopasowywać słowa kluczowe do streszczeń, zależy bezpośrednio od wybranej funkcji kosztu. W eksperymentach wykorzsytaliśmy i dwie różne metody:

#### A. CosineSimilarityLoss (CSL)

Funkcja ta traktuje zadanie jako problem **regresji**. Wynika to z faktu, że model analizuje pojedynczą, odizolowaną parę tekstów i dąży do przewidzenia precyzyjnej wartości na osi liczbowej, która opisuje ich relację. Wymaga ona podania par tekstów oraz konkretnej wartości liczbowej (oceny), która określa, jak bardzo te teksty są ze sobą powiązane.

* Dla każdego streszczenia tworzone są dwa rodzaje par:
    1.  **Para pozytywna:** (Streszczenie + prawdziwa fraza kluczowa) z oceną `1.0`.
    2.  **Para negatywna:** (Streszczenie + losowa fraza wyciągnięta z innego artykułu) z oceną `0.0`.
* **Cel treningu:** Model stara się tak dostosować swoje parametry, aby po obliczeniu podobieństwa cosinusowego między wektorami wynik był jak najbliższy zdefiniowanej ocenie (czyli `1.0` dla trafnych fraz i `0.0` dla błędnych).
* **Wada:** Wymaga ręcznego losowania tzw. "negatywów". Istnieje ryzyko, że wylosowane losowo słowo kluczowe z zupełnie innego artykułu przypadkowo będzie pasować semantycznie do naszego tekstu, co wprowadza szum informacyjny i dezorientuje model podczas nauki.

#### B. MultipleNegativesRankingLoss (MNRL)

Funkcja ta traktuje zadanie jako problem **klasyfikacji** wieloklasowej. Model nie dąży tutaj do dopasowania wyniku do sztywnej wartości liczbowej dla pojedynczej pary, lecz działa jak w teście wielokrotnego wyboru. Jego jedynym celem jest poprawne wskazanie (sklasyfikowanie) jednej właściwej frazy kluczowej spośród zbioru wielu niepasujących kandydatów podsuniętych w tej samej paczce danych.

* W tym przypadku przygotowuje się wyłącznie pary pozytywne (Streszczenie + prawdziwa fraza kluczowa). Model nie potrzebuje sztucznie i losowo dobieranych negatywów.
* Podczas treningu dane są przetwarzane w batchach o rozmiarze $B$ (np. 16 lub 32). Dla danego streszczenia z paczki, jego prawdziwa fraza kluczowa jest traktowana jako jedyny poprawny cel (pozytyw). Wszystkie pozostałe $B-1$ fraz kluczowych należących do *innych* streszczeń przetwarzanych w tym samym batchu automatycznie stają się dla niego przykładami negatywnymi.
* **Cel treningu:** Model uczy się maksymalizować podobieństwo poprawnej pary, jednocześnie minimalizując podobieństwo do wszystkich pozostałych fraz występujących w danym batchu. 
# Wyniki
## Część artykuł -> abstrakt
Oto lista modeli i hiperparametrów, dla których wyniki były najwyższe (na podstawie wszystkich ROUGE):
- pegasus-xsum, ograniczenie długości artykułu do 1700 tokenów, chunki długości 500, overlap 100 tokenów
	- {'rouge1': 0.3071, 'rouge2': 0.0733, 'rougeL': 0.1699, 'rougeLsum': 0.252}
- bart-large-cnn, ograniczenie długości artykułu do 750 tokenów, chunki długości 400, overlap 50 tokenów
	- {'rouge1': 0.3179, 'rouge2': 0.0872, 'rougeL': 0.1738, 'rougeLsum': 0.2482}
- flan-t5-base, ograniczenie długości artykułu do 1800 tokenów, chunki długości 400, overlap 50 tokenów
	- {'rouge1': 0.3212, 'rouge2': 0.0904, 'rougeL': 0.1719, 'rougeLsum': 0.2446}

Pełne wyniki modelu zamieściłem w pliku artykul_abstrakt_wyniki.md. Zamieszczony jest tam dodatkowo czas wykonywania całego testu jak i czas wykonania każdej iteracji. Nie zamieszczałem wyników dla artykułów ograniczonych do większych ilości tokenów, które jednak crashowały ze względu na przekroczenie limitu tokenów wejściowych
## Część abstrakt -> frazy kluczowe
Modele zostały przetestowane w dwóch różnych wariantach działania:
1. **"Top 10":** Model zawsze wybiera dokładnie 10 najwyżej ocenionych fraz kluczowych.
2. **"Threshold = 0.57":** Model zwraca tylko te frazy, których podobieństwo cosinusowe do dokumentu wynosi co najmniej 0.57 (wartość graniczna wybrana na oko, tak aby modele zwracały sensowną liczbę słów).

| Zbiór Danych | Model | Strategia | Precyzja (Precision) | Czułość (Recall) | Wynik F1 (F1-Score) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Inspec** | Model Bazowy | Top 10 | 0.2714 | 0.5206 | **0.3568** |
| | Model Bazowy | Threshold = 0.57 | 0.2525 | 0.2512 | 0.2519 |
| | Inspec_CSL | Top 10 | 0.2428 | 0.4920 | 0.3251 |
| | Inspec_CSL | Threshold = 0.57 | 0.1571 | 0.1571 | 0.1571 |
| | Inspec_MNRL | Top 10 | 0.2092 | 0.4225 | 0.2798 |
| | Inspec_MNRL | Threshold = 0.57 | 0.1852 | 0.1586 | 0.1709 |
| --- | --- | --- | --- | --- | --- |
| **KP20k** | KP20k_CSL | Top 10 | 0.1171 | 0.5786 | **0.1948** |
| | Model Bazowy | Top 10 | 0.1129 | 0.5781 | 0.1889 |
| | Model Bazowy | Threshold = 0.57 | 0.1165 | 0.1164 | 0.1164 |
| | KP20k_MNRL | Top 10 | 0.0974 | 0.4916 | 0.1625 |
| | KP20k_MNRL | Threshold = 0.57 | 0.0818 | 0.0793 | 0.0806 |
| | KP20k_CSL | Threshold = 0.57 | 0.0533 | 0.0533 | 0.0533 |

<img src="sbert_evaluation.png" alt="Wykres ewaluacji" style="width: 60%;">

![[sbert_evaluation.jpeg]]
## Połączenie modelów
Ze względu na rzadkość zbiorów danych, które zawierałyby zarówno pełny tekst artykułu jak i słowa kluczowe, postanowiliśmy przetestować ręcznie połączenie dwóch modeli. W tym celu jako tekst źródłowy posłużył nam tekst [artykułu z angielskiej wikipedii o NLP](https://en.wikipedia.org/wiki/Natural_language_processing) Oto wyniki:
Frazy kluczowe:
- natural language processing artificial
- natural language processing artificial intelligence machine
- words natural language processing artificial intelligence
- language processing artificial intelligence machine learning
- words natural language processing artificial
Abstrakt:
Key words: natural language processing, artificial intelligence, machine learning, speech recognition, text classification, linguistics, computer science, Georgetown University, Ross Quillian. The following is a chronology of key events in the field of natural language processing ( NLP), as provided by the National Science Foundation (NSF): The following is a chronology of key events in the field of natural language processing ( NLP)., by Tom Mikolov, University of Technology, Brno, Czech Republic. NLP is a branch of artificial intelligence (AI) that deals with the analysis of natural language such as English, Spanish, French, German, Italian, Russian, and Chinese. A probabilistic language model is more accurate than a rule-based system in the following ways:

# Wnioski
## Część artykuł -> abstrakt
Najciekawszym wnioskiem jest to, że ograniczanie długości dużo poniżej tego co model byłby w stanie znieść zwiększa efektywność. Ma to sens, ponieważ artykuły zwykle zaczynają się od wstępu, który omawia specyfikę omawianego zagadnienia i zapewne tam jest najwięcej kluczowych dla zadania informacji.

Sama jakość wyników jest gorsza niż normalnie. Przykładowo, wyniki dla bart-large-cnn dla artykułów CNN:
- ROUGE-1 on cnn_dailymail: 42.949
- ROUGE-2 on cnn_dailymail: 20.815
- ROUGE-L on cnn_dailymail: 30.619
Jest to raczej spodziewane, jako, że stosujemy w tym zadaniu chunkowanie, więc model tak naprawdę musi podsumować swoje własne podsumowania, co negatywnie wpływa na jakość modelu.
## Część abstrakt -> frazy kluczowe
#### A. Względny sukces fine tuningu na dużym zbiorze (KP20k)
W strategii "Top 10" **model `KP20k_CSL` (F1: 0.1948) pomyślnie prześcignął czysty Model Bazowy (F1: 0.1889)**. Nie jest to co prawda duża różnica, ale sugeruje to że
przy odpowiednio dużej liczbie danych treningowych (jak w KP20k), dodatkowe trenowanie (fine-tuning) ma sens i pozwala modelowi lepiej zrozumieć specyfikę wyciągania słów kluczowych niż w przypadku ogólnego modelu startowego.

#### B. "Top 10" wygrywa z progiem pewności
Przy pórównywaniu tych wariantów należy mieć na uwadze że w obu przypadkach nasze metryki mierzą trochę coś innego.
Natomiast jeśli wierzyć liczbom, to możemy uznać, że **strategia wyciągania sztywnej liczby 10 słów kluczowych radzi sobie znacznie lepiej** we wszystkich modelach.
* Przy sztywnym progu podobieństwa (`0.57`) drastycznie spada czułość/recall (bo na sztywno dość wysoko ustawiliśmy próg)
* Modele w trybie progowym stają się zbyt ostrożne i zwracają bardzo mało fraz, przez co "gubią" wiele poprawnych słów kluczowych (Recall na poziomie 5-15% dla modeli douczanych). 
* Wyjątkiem jest Model Bazowy, który w trybie progowym zachowuje stabilność (F1: 0.2519 na Inspec oraz 0.1164 na KP20k), co świadczy o jego bardzo dobrze skalibrowanej domyślnej przestrzeni wektorowej.

Tak naprawdę powinniśmy przetestować więcej wariantów, z różnymi wartościami progu, ale ocena modeli na dużym zbiorze KP20K potrafi trwać kilka godzin.

#### C. CosineSimilarityLoss (CSL) wygrywa z MNRL
W strategii "Top 10" **funkcja CSL okazała się lepsza od MNRL na obu zbiorach danych** (`0.3251` vs `0.2798` na Inspec oraz `0.1948` vs `0.1625` na KP20k). 
Oznacza to, że precyzyjne uczenie modelu relacji pozytyw/negatyw poprzez bezpośrednie sterowanie wartością podobieństwa cosinusowego (regresja) dało modelowi lepsze wyczucie niuansów semantycznych w parze dokument-fraza niż podejście czysto rankingowe z paczki (MNRL). Być może źle zastosowaliśmy metodę MNRL.

#### D. Douczanie na małym zbiorze
Na mniejszym zbiorze *Inspec* Model Bazowy wciąż pozostaje niedościgniony (F1: 0.3568). Potwierdza to regułę, że dla mniejszych zasobów danych tekstowych architektura `all-MiniLM-L6-v2` posiada tak dobre wektory startowe, że próba jej douczania na małej próbie (zbiór Inspec) prowadzi do lekkiego rozregulowania modelu i spadku jakości (tzw. overfitting do małego zbioru).
## Połączenie modelów
- Frazy kluczowe lubią się powtarzać
- Mimo tego, że w abstrakcie pojawiło się zdanie wymieniające słowa kluczowe, model ich nie użył (w przeciwieństwie do tego co zrobiłby człowiek w takiej sytuacji)