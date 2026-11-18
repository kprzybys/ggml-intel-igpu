
## Najlepszy wynik (kp, 16 GB)

29–34 s/zdjęcie po rozgrzaniu (ok. 110–120 zdjęć/h), 2026-11-18, commit bfa9ccb:
`GGML_BACKEND_PATH=~/gen9-wt-paddle/ggml-backend/libggml-gen9.so GEN9_CACHE_MB=5000 GEN9_EW_MIN_ROWS=64 llama-server …
-ngl 0 -fa on -ot '^gen9_load_backends_only$=CPU' -mmdev GEN9`. CPU: 32–59 s (kp dławi termicznie).

## Fakty (z pomiarów i odczytu kodu)

- Model: 32 warstwy, 24 gated delta net + 8 pełnej uwagi (d256, GQA 16/4, bramka wyjścia przeplatana per głowica,
  IMROPE 64/256 wymiarów), FFN SwiGLU 9216, embeddingi wiązane (LM head liczony tylko dla ostatniej pozycji).
  Enkoder ViT 24 × 1024, 16 × 64, GELU tanh, merger 2×2 → 2560. Szczegóły i poprawki: docs/qwen35-gpu-plan.md cz. 1.
- Na GPU dziś: MUL_MAT (F16 po dekwantyzacji), RMS_NORM+MUL, ADD, MUL, ROPE (192, część), FFN fused, IM2COL, normy
  enkodera. Na CPU: delta net (SSM_CONV, GATED_DELTA_NET, L2_NORM, gated norm), IMROPE tekstu, FA d256, FA d64×16
  enkodera (brak binarki dla HKV 16: gen9-gpu-blas lib/src/attn.c bins[]), część ROPE/CPY wizji.
- Pamięć: FP16 tekstu 7,1 GB + Q4 dla CPU tg 2,6 GB → swap na kp z pulpitem; CACHE 5000 najlepszy.
- Błąd: próg elementwise liczy wiersze (ggml_nrows), normy per głowica przy 1 tokenie przechodzą (16–32 wiersze)
  → 21 144 podziałów w generowaniu; obejście GEN9_EW_MIN_ROWS=64.
- gp: GPU czyta F16 13 GB/s, CPU 14,7 (1 kanał) — M = 1 przegrywa na GPU. kp: zmierzyć sufit odczytu GPU vs CPU
  (2 kanały) przed decyzją o tg na GPU.

## Następny krok

K2 (backlog 2): czysty profil przebiegu (GEN9_CACHE_MB=5000, bez GEN9_EW_MIN_ROWS, .so z 43acb1c) z GEN9_INFO=1,
KCL_PROFILE_KERNELS=1, KCL_PHASES=1 + vmstat (przebieg ze swapem > 20 s powtórzyć): udział GEMM / dekwantyzacji /
elementwise GPU / operacji CPU (delta net, IMROPE, FA d256, enkoder: FA d64, ROPE wizji) / czekania, osobno prefill
i tg; rozliczyć 136 podziałów (które operacje). Do rozdzielenia kosztów CPU: perf record na llama-server (-g, krótko).
Przewidywanie zapisać w runs.log przed pomiarem. Wynik ustawi kolejność backlogu 3–7.
Przed pomiarem skopiuj bieżący .so do ~/gen9-wt-qwen35/base/libggml-gen9-<commit>.so (baza A/B nie może być nadpisywana).

Baza A/B: ~/gen9-wt-qwen35/backend/build/ggml-backend/libggml-gen9.so (43acb1c, qwen35-gpu), prefix ~/gen9-wt-qwen35/prefix;
4 zdjęcia 133–136 s, tg 6,9–8,1 tok/s, teksty K1_a (results/qwen35-k1-kp-2026-11-19/).

## Backlog (kolejność do weryfikacji modelem; przestawiaj według danych)

1. ~~Poprawka progu elementwise~~ ZROBIONE K1 (43acb1c).
2. Profil czysty (bez swapu, CACHE 5000): udział GEMM / dekwantyzacji / operacji CPU / czekania w prefillu i w tg;
   liczba podziałów grafu na warstwę.
2b. Zestaw jakości PRZED pierwszym kernelem zmieniającym numerykę (K1 zgubił „odwrócony STOP” na 000724): 12–20 zdjęć
   (COCO val2017 + 2–3 zdjęcia z telefonu, bez osób prywatnych), dla każdego 3–6 kluczowych faktów (z podpisów COCO /
   obejrzenia), ocena opisu: ile faktów obecnych + zmyślenia; referencja CPU raz do pliku. Miara jakości = suma faktów,
   nie difflib.
3. Model + kernel GEMM czytający Q4_K/Q5_K/Q6_K bezpośrednio (prefill, M ≥ 32): usuwa 7,1 GB FP16 i dekwantyzację.
   Wyjście: results/qgemm-model-2026-11-13.txt, results/skinny-q4k-model-2026-11-13.txt (lekcja: pętla ograniczona
   wydawaniem instrukcji, nie pamięcią).
4. Operacje delta net na GPU w jednym zgłoszeniu z GEMM: SSM_CONV (k=4) + SiLU, L2_NORM q/k, GATED_DELTA_NET
   (prefill: postać chunkowa WY/UT, C ≤ 64 w SLM; tg: krok rekurencji dla N sekwencji, stan w miejscu), gated RMSNorm.
5. IMROPE tekstu na GPU.
6. FA d256 GQA 4:1 z bramką wyjścia (attn_gen: nowy kształt; sprawdzić rejestry/NS).
7. Enkoder: binarka FA d64 HKV 16; dlaczego ROPE wizji / CPY F16 zostały odrzucone (lista z rozgrzewki).
8. Partie zdjęć (-np 4/8, klient równoległy): kernel małych partii (M = N) czytający wagi skwantyzowane; stan delta net
   N sekwencji na GPU; porównanie z CPU tg w partiach (raz, do pliku).
9. Poziom ISA tylko dla pętli ograniczonych obliczeniami, które po 3–8 są blisko sufitu z modelu.

## Dziennik

- 2026-11-18: gp krok 1 (results/qwen35-vlm-gp-2026-11-18.txt, a6e06ec); kp baza 16 GB (bfa9ccb); plan Fable
  (docs/qwen35-gpu-plan.md, niezacommitowany); pętla przygotowana.
- 2026-11-18 23:56 K0: worktree qwen35-gpu (blas + backend), build z main, A/B new/old/new: teksty == A4 bajtowo,
  czas w szumie (132/150/149 s na 4 zdjęcia); baza A/B ustalona (results/qwen35-k0-kp-2026-11-18.txt, 6701419 na qwen35-gpu).
- 2026-11-19 00:07 K1: próg elementwise po tokenach (ew_tokens, 43acb1c na qwen35-gpu): 21 144 -> 136 podziałów bez
  obejścia, tg 6,9–8,1, czas w szumie; teksty inne niż A4, na 000724 zgubiony „odwrócony STOP” -> dodany zestaw jakości (2b).
