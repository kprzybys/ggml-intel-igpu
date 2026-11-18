# Qwen3.5-4B (VLM) na UHD 620: weryfikacja struktury i plan przebudowy obliczeń

Stan 2026-11-18. Analiza bez pomiarów: odczyt kodu i wyników, które już są w repo. Nic z części 2 nie jest
zaimplementowane. Metoda jak w `gen9-gpu-blas/docs/performance-model.md`: najpierw model z liczbami, potem jeden
wariant i pomiar.

Znaczniki: **[SRC]** odczyt kodu (llama.cpp 2cbe0ec w `~/src/llama.cpp`, backend w `~/gen9-wt-paddle/ggml-backend/ggml-gen9.cpp`),
**[MEAS]** pomiar z pliku w `results/`, **[EXT]** źródło zewnętrzne (config.json modelu na Hugging Face), **[EST]** szacunek
z jawnymi założeniami, **[HYP]** hipoteza do sprawdzenia.

Maszyna docelowa: gp-laptop, i5-8265U, 8 GB RAM, jeden kanał DDR4-2400 (19,2 GB/s teoretycznie), UHD 620 (24 EU).
Zmierzona przepustowość pamięci na gp: CPU ~14,7 GB/s, GPU 13,0 GB/s dla FP16 [MEAS, `gen9-gpu-blas/docs/kernel-guide.md:92-94`].

## 0. Wynik w skrócie

1. Opis struktury jest w zasadzie poprawny; poprawki w sekcji 1 (IMROPE zamiast M-RoPE, 2,7 zamiast 2,8 GB na token,
   trzy z czterech zdjęć testowych nie mają 300 tokenów, brakujące elementy delta net, możliwa warstwa MTP w GGUF).
2. Rekurencja delta net to 1,2 % FLOP modelu. Postać chunkowa nie zmniejsza liczby FLOP (0,9–1,1× sekwencyjnej),
   tylko zamienia ją w GEMM. Zysk na gp ≤ ~0,7 s/zdjęcie przy dużym nakładzie: **odłożyć**.
3. Generowanie (63 % czasu) jest ograniczone pamięcią i zostaje na CPU. Dźwignią są partie (N sekwencji czyta wagi raz)
   oraz ruch stanu delta net: ~300 MB na token na sekwencję przez trzy kopie [EST], którego partie nie dzielą.
4. W prefillu najdroższy nie jest enkoder (3,3 s z GEN9), tylko model tekstowy liczący tokeny obrazu (9,9 s na 300
   tokenów). GPU może go przejąć tylko dla wag, które mieszczą się w FP16; reszta ma zostać na CPU, a nie być
   dekwantyzowana przy każdym użyciu.
5. Pierwszy pomiar: profil czasu per operacja na CPU plus 4 i 8 równoległych żądań na samym CPU (sekcja 5).

## 1. Weryfikacja struktury

GGUF modelu nie ma na tym komputerze (jest na gp: `~/vlm-test/models/qwen35-4b-gguf/`), więc wartości metadanych
sprawdziłem z dwóch stron: kod llama.cpp (jak ich używa) i `config.json` z `huggingface.co/Qwen/Qwen3.5-4B` [EXT,
pobrany 2026-11-18, streszczony przez narzędzie, nie czytany bajt po bajcie]. Typów tensorów (Q4_K/Q6_K) nie
widziałem w pliku: wynikają z reguł `llama-quant.cpp`.

| Twierdzenie | Werdykt | Źródło |
|---|---|---|
| 32 warstwy, n_embd 2560, FFN SwiGLU 9216, vocab 248320 | zgodne | [EXT]; `qwen35.cpp:27` (32 warstwy + 2560 = typ 4B), `:467` (`LLM_FFN_SILU, LLM_FFN_PAR`) |
| embeddingi wiązane, token_embd Q6_K jako LM head | zgodne | `qwen35.cpp:44,51-52` (brak `output.weight` → `token_embd` z `TENSOR_DUPLICATED`); `llama-quant.cpp:564-582` (wiązany token_embd dostaje typ wyjścia: Q6_K); [EXT] tie_word_embeddings |
| 24 warstwy delta net + 8 pełnej uwagi, interwał 4 | zgodne | `qwen35.cpp:17-23` (`(i + 1) % 4 != 0` → rekurencyjna) |
| attn_qkv 2560→8192 = Q 16×128, K 16×128, V 32×128 | zgodne | `qwen35.cpp:59-65,81`; [EXT] 16 głowic klucza, 32 wartości, 128 |
| ssm_conv1d k=4 na 8192 kanałach | zgodne; splot jest depthwise (iloczyn 4 elementów na kanał), potem SiLU | `qwen35.cpp:83,390-393`; `ggml-cpu/ops.cpp:9899-9950` |
| alpha/beta 2560→32, ssm_a, ssm_dt.bias | zgodne | `qwen35.cpp:84-87,357-372` |
| stan 128×128 na głowicę, ~2 MB F32 na warstwę | zgodne: 32×128×128×4 B = 2,10 MB; 24 warstwy = 50,3 MB na sekwencję | `qwen35.cpp:386-387`; `ggml.c:6519-6521` |
| gated RMSNorm(128) z bramką 2560→4096, ssm_out 4096→2560 | zgodne: `RMSNorm(out) · silu(z)` | `qwen35.cpp:252-261,445,452` |
| FA: 16 Q / 4 KV, d_head 256, attn_q = zapytanie + bramka | zgodne; uzupełnienie niżej | `qwen35.cpp:72-73,271-328`; [EXT] |
| q/k RMSNorm | zgodne (per głowica, przed RoPE) | `qwen35.cpp:284-290,307-308` |
| częściowy RoPE 64 z 256, sekcje [11,11,10], baza 1e7 | zgodne co do liczb; **typ to IMROPE** (przeplatany M-RoPE), nie zwykły M-RoPE | [EXT] partial_rotary_factor 0,25, mrope_interleaved; `llama-model.cpp:3848-3855` (`LLAMA_ROPE_TYPE_IMROPE`) |
| enkoder: ViT 24×1024, 16×64, FFN 4096 GELU, LayerNorm z biasem, patch 16, dwa patch_embd, pos 48×48 + 2D RoPE, merger 2×2 → MLP, deepstack wyłączony | zgodne; uzupełnienia niżej | `tools/mtmd/models/qwen3vl.cpp:3-140`, `mtmd-graph.cpp:362-375`; [EXT] depth 24, 2304 pozycji, deepstack pusty |
| 640×480 → 1200 łatek → 300 tokenów | prawda tylko dla 039769 | log: 260 / 192 / 260 / 300 tokenów obrazu |
| ~2,8 GB wag na token, 14,6 GB/s, 76 % szczytu | **~2,69 GB**, 13,9 GB/s, 72 % z 19,2; wniosek (ograniczenie pamięcią) zostaje | obliczenie niżej |

Błędy i braki w opisie:

1. **RoPE tekstu to IMROPE.** Kernel `ROPE` backendu obsługuje `GGML_ROPE_TYPE_MROPE` tylko po `GEN9_EW_MROPE=1`
   (`ggml-gen9.cpp:62,1824`); IMROPE nie ma na liście trybów, więc RoPE tekstu zostanie na CPU [SRC].
2. **Bajty na token.** Reguła Q4_K_M: `use_more_bits` daje Q6_K dla `ffn_down` i tensorów „attn_v-podobnych”
   (w tym `attn_qkv` delta net) w 16 z 32 warstw (`llama-quant.cpp:513-515,659-660,715-721`; kategoria QKV:
   `:129-131,172-175`). Wynik: korpus 3569 M wag = 2,17 GB, LM head 636 M × 6,5625 bit = 0,52 GB, razem 2,69 GB
   [EST z reguł, nie z pliku]. 5,17 tok/s → 13,9 GB/s = 95 % zmierzonych 14,7 GB/s CPU na gp. Do tego dochodzi ruch
   stanu delta net (punkt 5), którego opis nie liczył.
3. **Zdjęcia testowe.** `prompt_n` 319 / 251 / 319 / 359 minus 59 tokenów tekstu = 260 / 192 / 260 / 300 tokenów obrazu,
   czyli 1040 / 768 / 1040 / 1200 łatek (`B_vision_only.json.server.log`: „with 260 / 192 / 260 / 300 new tokens”).
4. **Delta net, czego brakuje w opisie** [SRC]: (a) q i k są normalizowane L2 per głowica po splocie
   (`qwen35.cpp:428-429`); (b) bramka zaniku `g = softplus(alpha + dt_bias) · ssm_a`, stan mnożony przez `exp(g)`,
   `beta = sigmoid` (`:357-372`, `ops.cpp:11198-11209`); (c) kolejność w kroku: zanik, `delta = beta·(v − Sᵀk)`,
   `S += k ⊗ delta`, wyjście z **nowego** stanu razy `1/√128` (`ops.cpp:11208-11228`); (d) 32 głowice wartości dzielą
   16 głowic klucza przez `iv1 % 16` (kafelkowo, `ops.cpp:11167-11168`), więc pary głowic h i h+16 mają te same q, k;
   (e) stan splotu: 3 × 8192 F32 na sekwencję na warstwę (`delta-net-base.cpp:56-78`).
5. **Stan jest kopiowany trzy razy na token** [SRC]: `ggml_get_rows` w `build_rs` (`llama-graph.cpp:4069`, wywołane
   bez własnego gettera z `qwen35.cpp:386`), `memcpy` stanu wejściowego do wyjścia operacji (`ops.cpp:11182`) i
   `ggml_cpy` nowego stanu do pamięci rekurencyjnej (`delta-net-base.cpp:107-111`). To 3 × (odczyt + zapis) × 50,3 MB
   = ~300 MB ruchu na token na sekwencję [EST: zakłada, że żadna kopia nie zostaje w LLC 6 MB].
6. **Pełna uwaga.** Wyjście `attn_q` jest przeplatane per głowica: [Q 256 | bramka 256] × 16, a nie blok Q i blok
   bramek (`qwen35.cpp:283-300`). Bramka: `sigmoid`, mnożona przez wyjście uwagi przed `attn_output` 4096→2560 (`:322-328`).
7. **Enkoder.** QKV to jeden tensor 1024→3072 z biasem (`qwen3vl.cpp:81-97`); łatki są przed ViT przestawiane w grupy
   2×2 (`:18-31`); 2D RoPE obraca całe 64 wymiary głowicy (sekcje 4×16, `GGML_ROPE_TYPE_VISION`, `:14,104-109`);
   pozycje absolutne są interpolowane dwuliniowo z 48×48 (`:40`); GELU w wariancie tanh [EXT].
8. **Warstwa MTP.** Oryginał ma 1 warstwę MTP [EXT]; llama.cpp ładuje ją jako dodatkowy blok, ale nie wykonuje w
   głównym przebiegu (`qwen35.cpp:95-127,155-156`). Czy jest w tym GGUF: sprawdzić `n_layer_nextn` w logu ładowania na gp.
   Nie zmienia obliczeń, tylko rozmiar pliku.
9. **LM head tylko dla ostatniej pozycji: llama.cpp już to robi**, i to wcześniej niż LM head. W ostatniej warstwie
   wiersze są obcinane do `inp_out_ids` przed resztą i FFN (`qwen35.cpp:175-178`, `llama-graph.h:1109-1111`), więc FFN
   ostatniej warstwy i LM head liczą się tylko dla tokenów z `logits = true`.

## 2. Gdzie jest czas dziś

Z `results/qwen35-vlm-gp-2026-11-18/B_vision_only.json.server.log` (enkoder na GEN9, tekst na CPU), zdjęcie 039769
(1200 łatek, 300 tokenów obrazu, 359 tokenów promptu) [MEAS, odczyt znaczników czasu]:

| Etap | Czas | Skąd |
|---|---|---|
| start slotu → pierwszy `llama_decode` tokenów obrazu (preprocessing, 4 tokeny tekstu, enkoder) | 3,28 s | 2.17.039 → 2.20.320 |
| model tekstowy, 300 tokenów obrazu w jednej porcji | 9,91 s = 33 ms/token | 2.20.320 → 2.30.227 |
| model tekstowy, 51 + ostatnie tokeny tekstu | 2,5 s | 2.30.227 → koniec promptu (15,70 s razem) |
| generowanie | 193 ms/token | `eval time` |

Enkoder na CPU: ~6,1 s [EST: 3,28 + różnica promptu CPU − B = 18,5 − 15,7]. Zdjęcie nominalne (300 tokenów obrazu,
160 tokenów odpowiedzi) na samym CPU: 6,1 + 12,4 + 30,9 = **49,4 s**; z enkoderem na GEN9 46,6 s. Udziały:
enkoder 12 %, tekst w prefillu 25 %, generowanie 63 %.

Czas enkodera na GEN9 dla 768 / 1040 / 1200 łatek to 1,83 / 2,82 / 3,28 s. Dopasowanie t = 1,76 ms·n + 0,81 µs·n²
[EST z trzech punktów; pierwsze zdjęcie pominięte jako rozgrzewka]: część kwadratowa (uwaga d64×16 na CPU, 142 GFLOP
przy 1200 łatkach) to ~1,2 s z 3,3 s. Dla zdjęcia z telefonu przy domyślnym limicie (8464 łatki, 2116 tokenów) ta sama
formuła daje 15 + 58 s na enkoder i ~70 s na tekst w prefillu [EST, ekstrapolacja 7× poza zakres pomiaru].

Prefill tekstu na CPU: 7,14 GFLOP na token / 33 ms = ~215 GFLOPS-równoważnych (PL1, 4 wątki) [EST z MEAS].
Pierwsze zdjęcie miało 24,6 ms/token (PL2), kolejne 33–35 ms.

## 3. Model kosztów

Skrypt: obliczenia w tej sekcji są z prostego arkusza (parametry z sekcji 1); wszystkie [EST], chyba że oznaczone.

| Wielkość | Wartość |
|---|---|
| wagi w MUL_MAT korpusu | 3569 M (FFN 70,8 M/warstwę; delta net 42,1 M; pełna uwaga 36,7 M) |
| FLOP na token (korpus) | 7,14 GFLOP |
| FP16 całego korpusu | 7,14 GB; tensory Q6_K korpusu: 640 M wag = 1,28 GB FP16 |
| rekurencja delta net, sekwencyjnie | 3,67 MFLOP na token na warstwę; 88 MFLOP na token = **1,23 % korpusu** |
| stan delta net | 50,3 MB na sekwencję; ~300 MB ruchu na token na sekwencję (3 kopie) |
| uwaga tekstu d256, prefill 300 tokenów | 12 GFLOP (0,6 % FLOP prefillu); 2116 tokenów: 588 GFLOP |
| uwaga tekstu, 1 token przy 500 kluczach | 0,07 GFLOP, 16 MB K/V |
| enkoder 1200 łatek | GEMM 725 GFLOP, uwaga 142 GFLOP |

Stałe GPU użyte niżej [MEAS, inne pliki]: cały przebieg pp512 Qwen2.5-1.5B Q4_K_M 174–216 t/s = 540–660
GFLOPS-równoważnych (`results/ggml-backend-7b-budget-2026-11-13.txt`, `ggml-backend-min-batch-2026-11-13.txt`);
dekwantyzacja na GPU ~1,1 GB/s FP16 na kp, a na gp ~0,7 GB/s [EST: 799 dekwantyzacji w 32,75 s z logu A przy średnio
28,8 MB FP16 na tensor]; kernel uwagi 296–308 GFLOPS (`gen9-gpu-blas/docs/attention-gpu.md:177-180`).

## 4. Ocena wariantów

### 4.1 Delta net w prefillu: postać chunkowa

Dziś ggml-cpu liczy rekurencję token po tokenie, pętla zewnętrzna po (głowica, sekwencja), wewnętrzna po tokenach:
cztery przejścia po stanie 64 KB na token (zanik, iloczyn z k, aktualizacja rzędu 1, iloczyn z q), wątki dzielą
głowice (`ops.cpp:11163-11240`, `:11245-11284`) [SRC]. Stan jednej głowicy mieści się w L2, więc w prefillu z RAM
czytany jest raz na wywołanie.

Postać chunkowa dla bloku C tokenów (równoważna algebraicznie; a_t = exp(g_t), γ_t = ∏ a_s w bloku):

- Δ (C×128) z układu trójkątnego (I + B·L)·Δ = B·(V − Γ·K·S₀), gdzie L_ti = (γ_t/γ_i)(k_t·k_i) dla i < t;
- wyjście O = (Γ·Q·S₀ + M·Δ)/√128, M_ti = (γ_t/γ_i)(q_t·k_i) dla i ≤ t;
- stan S_C = γ_C·S₀ + K̃ᵀ·Δ, K̃_i = (γ_C/γ_i)·k_i.

Ilorazy γ liczy się z sum skumulowanych g (g ≤ 0), bez nadmiaru. Macierze Grama K·Kᵀ i Q·Kᵀ są wspólne dla pary
głowic wartości (punkt 4d sekcji 1).

| C | FLOP na token na warstwę | względem sekwencyjnej | Δ + L w FP32 |
|---|---|---|---|
| 16 | 3,34 M | 0,91× | 9 KB |
| 32 | 3,54 M | 0,96× | 20 KB |
| 64 | 3,93 M | 1,07× | 48 KB |
| 128 | 4,72 M | 1,29× | 128 KB |

Wnioski [EST]:

- Postać chunkowa **nie oszczędza FLOP**; zamienia operacje poziomu 1–2 na GEMM. Największy blok, którego Δ i L
  mieszczą się w SLM jednego podslice'a (64 KB), to C = 64; S₀ (64 KB w FP32) trzeba czytać strumieniowo jak wagę.
  Rejestry: 128 GRF × 32 B = 4 KB na wątek, więc Δ nie mieści się w rejestrach dla żadnego sensownego C.
- Stan musi zostać w FP32 (akumuluje się przez tysiące tokenów), więc sufit to 410 GFLOPS, nie 803.
- Cała rekurencja 300 tokenów to 26 GFLOP. Na CPU szacuję 0,6–0,75 s z 9,9 s (2–2,5 ms/token przy przejściach po L2)
  [EST, niezmierzone]. GPU przy 300 GFLOPS zrobiłby to w ~0,1 s. Zysk ≤ ~0,6 s na zdjęcie (1,3 %) za nowy kernel z
  podstawianiem trójkątnym i bramką FP64.
- Synchronizacja GPU→CPU→GPU wokół rekurencji kosztuje ~0,2 ms na czekanie (`kernel-guide.md:95-97`), czyli
  dziesiątki ms na przebieg. To nie jest powód, żeby przenosić delta net.

**Decyzja: nie budować.** Wrócić, jeśli profil z sekcji 5 pokaże udział rekurencji > 10 % prefillu.

### 4.2 Fuzje projekcji

- qkv + gate + alpha + beta jako jeden GEMM (wspólne wejście, N = 12352): oszczędza trzy pakowania aktywacji
  (300×2560 FP16 = 1,5 MB każde) i trzy zgłoszenia, razem < 1 ms na warstwę, 20–40 ms na przebieg (0,3 %) [EST].
  Alpha i beta (N = 32) są złym kształtem dla GPU. Backend ma już grupowanie MUL_MAT na jednym wejściu (64 grupy w
  logu A); rozszerzyć je tylko wtedy, gdy wyjdzie za darmo.
- conv1d + SiLU w epilogu: splot potrzebuje trzech poprzednich wierszy, więc to nie jest epilog per element, tylko
  osobny kernel w tym samym zgłoszeniu. Koszt dziś ~5 ms na warstwę przy 300 tokenach (4 przejścia po 9,8 MB),
  ~0,12 s na przebieg [EST].
- gated RMSNorm + ssm_out: wzorzec „norma pisze spakowane wejście GEMM” już istnieje dla LayerNorm (192 użycia w logu
  B); wersja RMS per 128 z mnożeniem przez silu(z) oszczędza jedno przejście, ≤ 1 ms na warstwę [EST].

**Decyzja: razem ≤ ~0,3 s na zdjęcie; nie teraz.** Mają sens dopiero wtedy, gdy warstwa delta net jest w całości na
GPU, a to wymaga wag w FP16 (4.4).

### 4.3 Uwaga

- **Enkoder, d64 × 16 głowic (G = 1).** Tabela binariów ma d64 z G = 1 dla 20 i 8 głowic (whisper, NeMo), brakuje
  wpisu dla 16 (`gen9-gpu-blas/lib/src/attn.c:25-34`) [SRC]. To ten sam kernel z innym HKV. Zysk przy 1200 łatkach:
  ~1,2 s → ~0,5 s (142 GFLOP przy ~300 GFLOPS) [EST]; przy 8464 łatkach 58 s → ~24 s i trzeba dzielić uruchomienia
  (294 GFLOP na warstwę > limit 640 ms). **Warto, mały nakład.**
- **ROPE wizji i CPY F16 w enkoderze.** Kod `supports_op` je obsługuje (`ggml-gen9.cpp:1758-1768,1808-1820`), a na gp
  zostały odrzucone. Kształty z logu spełniają warunki, które widzę w kodzie, więc podejrzewam
  `gen9blas_rope_multi_supported()` / `gen9blas_cpy_supported()` w bibliotece na gp [HYP]. Sprawdzić przed pisaniem
  czegokolwiek (`GEN9_EW_DEBUG`).
- **Tekst, d_head 256, GQA 4:1.** 12 GFLOP na prefill 300 tokenów (~0,1–0,15 s na CPU), < 1 ms na generowany token
  [EST]. Kernel wymaga innego podziału niż obecne (dwa wiersze FP32 przy d256 nie mieszczą się w GRF,
  `attention-gpu.md:226-227`). **Nie budować dla zdjęć ~300 tokenów**; przy 2116 tokenach to 588 GFLOP (~6 s na CPU)
  i wtedy wraca na listę. Bramka wyjścia to mnożenie per element, bez znaczenia.

### 4.4 Pamięć gp i wagi w FP16

Fakty: przebieg A trzymał budżet 40 % RAM (~3 GB), 880 użyć wag poza budżetem, 1015 dekwantyzacji w 66,7 s, z tego
25,0 s w alokacji na ścieżce CPU; generowanie spadło do 3,8–5,0 tok/s [MEAS, `results/qwen35-vlm-gp-2026-11-18.txt`].

Generowanie zostaje na CPU i czyta Q4_K z mmap, więc kopia FP16 jest dodatkiem tylko dla prefillu. Bilans 7,6 GB:
mmap modelu 2,7 GB, mmproj F16 0,66 GB i jego spakowana kopia 0,66 GB, stany 50 MB × N, KV, bufory, system. Na FP16
tekstu zostaje **~1,3–2,0 GB** [EST]; 3 GB z przebiegu A to za dużo.

Próg opłacalności dekwantyzacji przy każdym użyciu [EST]: koszt 2 B / 0,7 GB/s na wagę, zysk na token
2 FLOP × (1/215 − 1/600 GFLOPS) → **M\* ≈ 480 tokenów** w porcji (na kp z 1,1 GB/s ~320). Poniżej tego waga spoza
budżetu ma iść na CPU. Dziś idzie na GPU od 8 tokenów (`ggml-gen9.cpp:1696-1702`), stąd wynik A.

| Wariant | Prefill tekstu, 359 tokenów | Nakład |
|---|---|---|
| dziś B (wszystko na CPU) | 12,4 s [MEAS] | – |
| (a) FP16 dla 1,3–2,0 GB wag, reszta na CPU; próg M\* dla wag spoza budżetu | ~10,3–11,1 s | mały: reguła w `supports_op`, wybór całych bloków FFN |
| (b) jak (a) + porcje ≥ 1200 tokenów (kilka zdjęć naraz albo duże zdjęcie), dekwantyzacja per użycie | ~1,7× szybciej niż CPU przy 1200 tokenach (23 vs 40 s) | średni: porcje między slotami wymagają własnego sterownika, bo serwer dekoduje obraz per slot (`server-context.cpp:945`) |
| (c) GEMM czytający Q4_K bezpośrednio (dekodowanie w pętli), Q6_K w FP16 (1,28 GB) | ~6,5 s [EST na EST] | duży: ręczny ISA; pętla FP16 jest issue-bound z 0–1 wolnym rejestrem, szacunek +12,5 % instrukcji nigdy nie był mierzony (`kernel-guide.md:76-83`) |

Wariant (c) ma ładną własność: tensory Q6_K korpusu to dokładnie 1,28 GB FP16, więc mieszczą się w budżecie, a
kernel potrzebny jest tylko dla Q4_K. Ale wersja małych partii tego samego pomysłu nie spełniła przewidywania
(issue-bound przy 38 % szczytu FP32, `results/skinny-q4k-model-2026-11-13.txt`), więc (c) wymaga najpierw
mikrobenchmarku pętli, nie kernela.

**Decyzja: (a) teraz, (b) razem ze sterownikiem partii, (c) dopiero po mikrobenchmarku.**

### 4.5 Generowanie

Model [EST]: krok dla N sekwencji ≈ między max(t_pam, t_obl) a ich sumą, gdzie
t_pam = (2,69 GB + N × ruch stanu) / 14,7 GB/s, t_obl = N × c.

- N = 1: 2,69 + 0,30 GB → 203 ms; zmierzone 193 ms. Zgodne z ograniczeniem pamięcią.
- c nie jest znane. Optymistycznie 33 ms (tempo prefillu). Pesymistycznie 72–93 ms: na kp Qwen2.5-1.5B Q4_K_M miał
  124–130 ms przy 4 tokenach i 268–321 ms przy 8, czyli 31–40 ms/token przy 12,5 ms/token w pp512
  [MEAS, `ggml-backend-min-batch-2026-11-13.txt`, `skinny-q4k-model-2026-11-13.txt`], przeskalowane ×2,32.
  Nie wiem, czy to efekt krótkich przebiegów `llama-bench`, czy trwała cecha małych partii.

| N | krok, 3 kopie stanu | ms/token | generowanie 160 tokenów |
|---|---|---|---|
| 1 | 193 ms [MEAS] | 193 | 30,9 s |
| 4 | 265–370 ms | 66–93 | 10,6–14,9 s |
| 8 | 350–740 ms | 44–93 | 7,0–14,9 s |

- **Stan w miejscu** (jedna aktualizacja zamiast trzech kopii: −200 MB na token na sekwencję): przy N = 8 człon
  pamięci 347 → 238 ms. Przy N = 8 ruch stanu (2,4 GB) jest prawie równy wagom (2,69 GB), więc to druga dźwignia po
  samych partiach. Wymaga zmiany w llama.cpp/ggml albo obsługi `GATED_DELTA_NET` + `GET_ROWS` + `CPY` jako jednej
  operacji w ścieżce CPU backendu. Wynik bitowo ten sam (te same działania, mniej kopii).
- **GPU w generowaniu: nie na gp.** FP16 to 7,14 GB przy 13 GB/s = 550 ms na krok niezależnie od N ≤ 16 i nie mieści
  się w RAM. Kernel Q4_K małych partii (v2, KT 8) dałby ~530 ms na 8 tokenów = 66 ms/token [EST z MEAS na kp:
  139 ms × 2,32 dla części Q4_K, 2,55 GB FP16 dla Q6_K i LM head, ~70 ms czekań], czyli w środku przedziału CPU.
  Decyzja zależy od c; do rozważenia tylko, jeśli pomiar pokaże wariant pesymistyczny.
- **Podział CPU/GPU w trakcie generowania:** ggml wykonuje podziały grafu po kolei, więc CPU i GPU nie czytają
  jednocześnie; podział dodaje czekania i nie dodaje przepustowości. Równoległy odczyt mógłby zbliżyć się do 19,2
  GB/s (+30 % względem 14,7) [HYP], ale wymaga asynchronicznego harmonogramu. Odrzucone.
- **Rekurencja dla N sekwencji:** operacja już dzieli pracę po (głowica × sekwencja) na wątki (`ops.cpp:11250`);
  postać chunkowa przy 1 tokenie na sekwencję jest tożsama z sekwencyjną. Nic do zrobienia poza kopiami stanu.
- **LM head:** czytany raz na krok dla wszystkich N (0,52 GB, 19 % bajtów przy N = 1); partie dzielą go same.
  Dokładnych skrótów dla argmax nie widzę; ograniczenie słownika zmieniałoby wynik.
- **Enkoder równolegle z generowaniem** [HYP]: enkoder na GPU jest ograniczony obliczeniami, generowanie na CPU
  pamięcią, więc zasoby się uzupełniają. Serwer ma jedną pętlę, więc wymaga to własnego sterownika (wątek
  libmtmd + wątek `llama_decode`). Ryzyko: wspólny limit mocy PL1.

Uwaga praktyczna: serwer w pomiarach miał już 4 sloty (`n_slots = 4`, domyślne `-np` auto, `server.cpp:126-129`), a
klient wysyłał żądania po kolei. Partie N = 4 to zmiana w kliencie, nie w serwerze. Sekwencje w jednej porcji muszą
mieć równą długość (`GGML_ASSERT(ubatch.equal_seqs())`, `qwen35.cpp:349`; `split_equal`, `llama-batch.cpp:659`), co
przy generowaniu po 1 tokenie jest spełnione.

## 5. Kolejność wdrażania

Zdjęcie nominalne: 300 tokenów obrazu, 359 promptu, 160 odpowiedzi. E = enkoder, P = tekst w prefillu,
G = generowanie. Wszystkie wiersze poza 0 i 1 to [EST]; przedziały G pochodzą z nieznanego c (4.5).

| Krok | Co | E + P + G (s) | s/zdjęcie | zdjęć/h | Nakład |
|---|---|---|---|---|---|
| 0 | CPU | 6,1 + 12,4 + 30,9 | 49,4 | 73 | – |
| 1 | enkoder na GEN9 (jest, przebieg B) | 3,3 + 12,4 + 30,9 | 46,6 | 77 | zrobione |
| 2 | 4 żądania naraz (potem `-np 8`) | 3,3 + 12,4 + 7–15 | 23–31 | 117–158 | zmiana klienta |
| 3 | stan delta net w miejscu | G −1,5…−2,5 | 21–29 | 124–171 | średni (CPU) |
| 4 | uwaga d64×16 + ROPE/CPY enkodera na GPU | E 3,3 → ~2,1 | 20–28 | 129–180 | mały |
| 5 | FP16 dla 1,3–2,0 GB wag + próg M\* | P 12,4 → ~10,5 | 18–26 | 138–200 | mały |
| 6 | sterownik: enkoder równolegle z generowaniem, porcje prefillu kilku zdjęć | −2…−4 [HYP] | 15–24 | 150–240 | średni |
| 7 | GEMM Q4_K bezpośrednio | P → ~6,5 | 12–20 | 180–300 | duży, po mikrobenchmarku |
| – | odłożone: delta net chunkowo na GPU, fuzje projekcji, uwaga d256, GPU w generowaniu | ≤ 1 s razem | | | |

Założenia, które mogą przewrócić tabelę: c dla małych partii na CPU (krok 2), rzeczywisty ruch stanu (krok 3),
tempo dekwantyzacji i GEMM na gp przy jednym kanale (kroki 5–7 opierają się na stałych z kp), limit mocy przy
jednoczesnej pracy CPU i GPU (krok 6).

Osobna decyzja poza „równoważną przebudową”: limit tokenów obrazu. Przy 2116 tokenach wszystko poza generowaniem
rośnie ~7× (sekcja 2) i kolejność zmienia się na: uwaga enkodera na GPU, prefill tekstu (5–7), dopiero potem partie.

### Pierwszy krok do pomiaru (bez nowego kodu, bez GPU)

1. **Profil per operacja na CPU**: jeden prefill 300 tokenów obrazu i ~100 kroków generowania, `perf record` na
   `llama-server` z `-ngl 0`. Odczytać udziały: `ggml_compute_forward_gated_delta_net`, `ssm_conv`, `get_rows` i
   `cpy`/`memcpy` (kopie stanu), `flash_attn_ext`, `mul_mat`. Przewidywania do zapisania przed pomiarem: rekurencja
   6–8 % prefillu; kopie stanu + rekurencja 5–10 % kroku generowania; uwaga d256 < 2 %.
2. **4 i 8 równoległych żądań na samym CPU** (te same 4 zdjęcia, `-np 4` i `-np 8`, temp 0): krok na N tokenów i
   tok/s łącznie. Przewidywanie: N = 4 265–370 ms na krok, N = 8 350–740 ms. Wynik rozstrzyga c, a przez to kroki 3
   i ewentualne GPU w generowaniu.

Obalone, jeśli: krok przy N = 4 > 400 ms (wtedy partie dają < 2× i trzeba najpierw zrozumieć małe partie na CPU),
albo kopie stanu < 2 % kroku (wtedy krok 3 wypada).

## 6. Czego nie sprawdziłem

- Metadanych i typów tensorów w samym pliku GGUF (plik jest na gp); bajty na token wynikają z reguł kwantyzacji.
- `config.json` znam ze streszczenia narzędzia, nie z surowego pliku.
- Żadna liczba z sekcji 4–5 poza oznaczonymi [MEAS] nie była mierzona; stałe GPU pochodzą głównie z kp (dwa kanały)
  i z modelu 1.5B.
- Stabilności numerycznej podstawiania trójkątnego w postaci chunkowej (4.1) w FP32.
- Przyczyny odrzucenia ROPE/CPY enkodera na gp (4.3) — to hipoteza z odczytu kodu.
