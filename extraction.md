## Wyciąganie słów (fraz) kluczowych

Celem niniejszego projektu jest stworzenie systemu zdolnego do ekstrakcji fraz kluczowych (n-gramów) ze streszczeń (abstractów) artykułów naukowych. Zadanie to polega na odnalezieniu w tekście takich sformułowań, które najlepiej oddają jego sens i mogą służyć jako jego skrótowe podsumowanie.
Nasze rozwiązanie jest bardzo proste i opiera się na użyciu model językowych kodujących frazy do wektorów aby porównywać ich bliskość semantyczną.

### 1. Wybór Zbiorów Danych

Do wytrenowania i przetestowania modeli wykorzystaliśmy dwa popularne zbiory danych udostępnione przez **MIDAS Research Laboratory** dostępne na platformie Hugging Face, które są przygotowane właśnie pod takie przypadki. Oba zbiory składają się ze streszczeń artykułów naukowych (w języku angielskim) z dziedziny około informatycznej. Zdecydowaliśmy się na zawężenie tematyki artykułów, aby mieć szansę z zastosowaniem nieco mniejszych modeli.

* **Inspec**: Mniejszy zbiór danych zawierający streszczenia artykułów naukowych (1000 treningowych i 500 testowych) głównie z dziedziny elektroniki i informatyki. Ze względu na mniejszy rozmiar, łatwiej się z nim pracuje i z uwagi na krótszy czas treningu i ewaluacji modelu na dancyh testowych.

* **KP20k**: Znacznie większy zbiór zawierający 20 tysięcy rekordów testowych (i ponad 500 tysięcy rekordów treningowych) z zakresu informatyki. Pozwala on na sprawdzenie, jak nasz pomysł radzi sobie na dużą skalę oraz jak dobrze model generalizuje wiedzę na bardziej zróżnicowanych tekstach.

Oba zawierają podobny zestaw kolumn, spośród których wykorzystujemy dwie:

* ```document``` - streszczenie artykułu
* ```extractive_keyphrases``` - lista przygotowanych z góry *ekstraktywnych* fraz kluczowych, to znaczy takich obecnych fizycznie w tekście (z poprawką na wycięcie słów nieznaczących).

Zdecydowaliśmy się na ograniczenie ekstrakcji fraz kluczowych wyłącznie do streszczeń artykułów naukowych, rezygnując z przetwarzania ich pełnej treści. Zrobiliśmy to z kilku powodów:

* Streszczenie z natury stanowi esencję całego artykułu. W dobrym streszcenie prawie na pewno znajdą się wszystkie kluczowe pojęcia, cele i wyniki badań. Pracujemy dzięki temu na tekście o wysokim stosunku "sygnału do szumu", co teoretycznie zwiększa szansę na zadziałanie naszego prostego algorytmu.

* Context window względnie małych transformerów (jakich jak użyty przez nas all-MiniLM-L6-v2) jest dość mały – najczęściej wynosi on 512 tokenów (w przypadku użytego modelu bazowego jest to 256). Pełne artykuły naukowe są wielokrotnie dłuższe. Ich przetworzenie wymagałoby tekstu na mniejsze fragmenty (chunking), czego nie chcieliśmy robić.

* Generowanie n-gramów od 1 do 6 na przestrzeni całego, kilkustronicowego artykułu wygenerowałoby dziesiątki tysięcy potencjalnych fraz. Większość z kandydatów stanowiłoby szum, niemający szans na bycie dobrą frazą kluczową. (powtarzalne zwroty, opisy wykresów itd.). Porównywanie tych wszystkich wektorów bardzo wydłużyłoby czas obliczeń.

* Zbiory **Inspec** oraz **KP20k** (mające tylko streszczenia) są bardzo wygodne w użyciu i chcieliśmy spróbować przeprowadzić nasz eksperyment na nich

### 2. Architektura Rozwiązania

Zaimplementowane rozwiązanie opiera się w całości o geometrię wektorów (embeddingów).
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
  
---
Jeśli chodzi o wybór modelu kodującego, zdecydowaliśmy się na SBERT zamiast zwykłego BERT, z uwagi na jego większą praktyczność.
Różnica między nimi polega na sposobie przetwarzania tekstów.
Klasyczny BERT (Cross-Encoder) aby porównać dwa teksty, musi przyjąć je jednocześnie na wejściu jako parę. Oznacza to, że jeśli dla jednego dokumentu mamy 100 potencjalnych fraz kluczowych (w praktyce jest ich o wiele więcej), musielibyśmy uruchomić model BERT aż ponownie dla każdej pary osobno.
Gdyby nasz program miał być zastosowany w prawdziwym życiu np. do wyszukiwania artykułów po słowach kluczowych (nie zaimplementowaliśmy takiego rozwiązania), to przy tysiącach artykułów narzut z ponownego uruchamiania BERT-a byłby marnotrawstwem.

Z kolei SBERT (Bi-Encoder) działa w architekturze tak zwanej [sieci syjamskiej](https://towardsdatascience.com/sbert-deb3d4aef8a4/). Polega to na tym że wejścia (frazy kandydaci) mogą być jednocześnie przetworzone przez tę samą sieć, jednak bez wpływania na siebie nawzajem.  Pozwala na zakodowanie dokumentu tylko raz i zapisanie go w postaci wektora. Następnie niezależnie koduje frazy kluczowe. Sam proces porównania wektorów (podobieństwo cosinusowe) to proste operacje matematyczne, które nie są wymagające obliczeniowo.

Dzięki SBERT proces trenowania i późniejszego wyciągania słów kluczowych jest o wiele szybszy, co pozwoliło nam na przetwarzanie większego zbioru danych, takich jak KP20k (trening modelu trwał tutaj około godziny z dostępem do akceleracji CUDA).

### 3. Model bazowy

Zdecydowaliśmy się wybrać bazowy model sbert [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

Jako model bazowy wybraliśmy **`all-MiniLM-L6-v2`** z biblioteki Sentence Transformers, popularny model do generowania embeddingów.

Jest to model skompresowany (posiada tylko 6 warstw transformera, w porównaniu do 12 warstw w standardowym modelu BERT). Dzięki temu jest szybszy w obsłudze na naszym *zwykłym* sprzęcie, co ma duże znaczenie przy większym zbiorze *KP20k*. Mimo mniejszych rozmiarów i mniejszego zużycia pamięci, model ten reklamowany jest jako bardzo skuteczny.
Do tego był fabrycznie trenowany na ponad miliardzie par zdań z różnych dziedzin, co daje mu solidną podstawę do rozumienia ogólnego kontekstu i relacji między słowami jeszcze przed rozpoczęciem fine-tuningu.

---

### 3. Zastosowane funkcje kosztu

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

### 4. Wyniki eksperymentów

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

---

### 5. Wnioski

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