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

Funkcja ta traktuje zadanie jako problem **regresji**. Wymaga ona podania par tekstów oraz konkretnej wartości liczbowej (oceny), która określa, jak bardzo te teksty są ze sobą powiązane.

* Dla każdego streszczenia tworzone są dwa rodzaje par:
    1.  **Para pozytywna:** (Streszczenie + prawdziwa fraza kluczowa) z oceną `1.0`.
    2.  **Para negatywna:** (Streszczenie + losowa fraza wyciągnięta z innego artykułu) z oceną `0.0`.
* **Cel treningu:** Model stara się tak dostosować swoje parametry, aby po obliczeniu podobieństwa cosinusowego między wektorami wynik był jak najbliższy zdefiniowanej ocenie (czyli `1.0` dla trafnych fraz i `0.0` dla błędnych).
* **Wada:** Wymaga ręcznego losowania tzw. "negatywów". Istnieje ryzyko, że wylosowane losowo słowo kluczowe z zupełnie innego artykułu przypadkowo będzie pasować semantycznie do naszego tekstu, co wprowadza szum informacyjny i dezorientuje model podczas nauki.

#### B. MultipleNegativesRankingLoss (MNRL)

Funkcja ta traktuje zadanie jako problem **klasyfikacji**.

* W tym przypadku przygotowuje się wyłącznie pary pozytywne (Streszczenie + prawdziwa fraza kluczowa). Model nie potrzebuje sztucznie i losowo dobieranych negatywów.
* Podczas treningu dane są przetwarzane w batchach o rozmiarze $B$ (np. 16 lub 32). Dla danego streszczenia z paczki, jego prawdziwa fraza kluczowa jest traktowana jako jedyny poprawny cel (pozytyw). Wszystkie pozostałe $B-1$ fraz kluczowych należących do *innych* streszczeń przetwarzanych w tym samym batchu automatycznie stają się dla niego przykładami negatywnymi.
* **Cel treningu:** Model uczy się maksymalizować podobieństwo poprawnej pary, jednocześnie minimalizując podobieństwo do wszystkich pozostałych fraz występujących w danym batchu. 