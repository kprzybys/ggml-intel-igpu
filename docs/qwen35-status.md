
## Najlepszy wynik (kp, 16 GB)

25,0 s/zdjęcie (~144 zdjęć/h), 4 zdjęcia naraz (llama-server -np 4 + klient równoległy ~/vlm-gen9/llama_vlm_par.py),
2026-11-19 K8 (79b72dc na qwen35-gpu): GGML_BACKEND_PATH=~/gen9-wt-qwen35/base/libggml-gen9-k7.so (z prefix
~/gen9-wt-qwen35/prefix, b9ed855) GEN9_CACHE_MB=5000 llama-server … -np 4 -c 8192 -ngl 0 -fa on
-ot '^gen9_load_backends_only$=CPU' -mmdev GEN9. Pojedynczo: ~29–31 s. CPU -np 4: 27,7 s; CPU pojedynczo 32–59 s.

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

K15: integracja kerneli małych partii do biblioteki (~/gen9-wt-qwen35/blas, gałąź qwen35-gpu). Najpierw odczyt, jak
biblioteka buduje kernele z lib/kernels/*.cl (gen_kernels.py, lista kerneli, kontrola spill/scratch) i jak wygląda
API dla wag Q (gen9blas_pack_b_q, packed.c, gen9blas_ml.h). Projekt (zapisać przed kodem w results):
- nowy plik lib/kernels/skinny_q.cl: skinny_q4k_t4 / q5k_t4 / q6k_t4 (z bench/skinny_q4k.cl), RW 4, KT 8, SPLIT jako
  argument lub stała; kernel przepakowania aktywacji F32 M×K -> At[K][8] (zera dla t ≥ M); kernel przepakowania Q6_K
  210 -> 224 B (raz na wagę, wynik w buforze GPU jak packed B).
- API (gen9blas_ml.h, niestabilna część): gen9blas_mm_q_small(qtype, K, N, W (host ptr, wiersze row_bytes), M ≤ 8,
  A F32 M×K, lda, Y F32 M×N, ldy) -> GEN9BLAS_DECLINED gdy nieobsługiwane; dla Q6_K uchwyt przepakowanej wagi
  (gen9blas_qweight *gen9blas_qweight_prepare(qtype, K, N, W, row_bytes) + free), Q4_K/Q5_K czytane przez userptr wprost.
- test w bibliotece (tests/ albo bench) vs referencja FP64 z ggml, kształty Qwen3.5, M = 1..8; spill/scratch 0 pod kcl
  (gen_kernels.py odrzuca). Pod kcl (nie NEO!) — wynik musi być identyczny z bench (NEO).
Potem K16: backend MUL_MAT dla 1 < M ≤ 8 (próg), wagi Q4_K/Q5_K/Q6_K bez kopii FP16; test-backend-ops; K17: -np 8 e2e.

Baza: najlepiej 4 naraz 25,0 s/zdjęcie (K8). Kernele bench: Q4 1,71 / Q5 2,05 / Q6 2,22 ms na 8192×2560 KT 8 (K14).

## Backlog (kolejność do weryfikacji modelem; przestawiaj według danych)

Bilans prefillu zdjęcia (K6): tekst ~70 % (GEMM 3,8 s przy suficie, dekwantyzacja przy użyciu 1,7 s, CPU ops 1,3 s),
enkoder ~22 % (GEMM 1,1 s, FA d64 CPU 0,65 s), narzut serwera ~8 %. Generowanie (CPU) ~65 % czasu całego zdjęcia.

1. ~~Poprawka progu elementwise~~ ZROBIONE K1 (43acb1c).
2. ~~Profil czysty~~ ZROBIONE K2 (ff6f726): GEMM 36 % (przy suficie), dekwantyzacja 25 % (8,9 s CPU: Q5_K), CPU ops 28 %, execbuf 5 %.
   Było: Profil czysty (bez swapu, CACHE 5000): udział GEMM / dekwantyzacji / operacji CPU / czekania w prefillu i w tg;
   liczba podziałów grafu na warstwę.
2b. Zestaw jakości PRZED pierwszym kernelem zmieniającym numerykę (K1 zgubił „odwrócony STOP” na 000724): 12–20 zdjęć
   (COCO val2017 + 2–3 zdjęcia z telefonu, bez osób prywatnych), dla każdego 3–6 kluczowych faktów (z podpisów COCO /
   obejrzenia), ocena opisu: ile faktów obecnych + zmyślenia; referencja CPU raz do pliku. Miara jakości = suma faktów,
   nie difflib.
2a. ~~Q5_K na GPU~~ ZROBIONE K3 (1876cfe/921e26b): prefill −14,5 %, teksty bajtowo identyczne; zostaje 5,4 s
   dekwantyzacji (2,5 s kernele + ~2,9 s narzutu na użycie) -> argument za pozycją 3.
2c. ~~Rozbicie operacji CPU tekstu~~ ZROBIONE K4 (d697932, tools/op_profile): tekst poza GEMM ~1,3 s/zdjęcie;
   enkoder ~4–5 s/zdjęcie niewyjaśniony -> K5. tg: kopie stanu ~8,5 ms/krok (6,5 %).
   Było: Rozbicie ~14 s operacji CPU (4 zdjęcia): harness ggml-cpu z kształtami Qwen3.5 (GATED_DELTA_NET, SSM_CONV,
   L2_NORM, IMROPE, FA d256, FA d64×16 wizji, unary) -> kolejność 4–7. perf wymaga perf_event_paranoid ≤ 2 (pytanie
   do Karola, nie blokuje).
2d. execbuf 834 µs CPU/wywołanie (K2; norma 7–28 µs), 10,9 obiektów/execbuf — 2,6 s na 4 zdjęcia.
3. (K9: dla tg partią WARUNEK — K10.) Model + kernel GEMM czytający Q4_K/Q5_K/Q6_K bezpośrednio (prefill, M ≥ 32): usuwa 7,1 GB FP16 i dekwantyzację.
   Wyjście: results/qgemm-model-2026-11-13.txt, results/skinny-q4k-model-2026-11-13.txt (lekcja: pętla ograniczona
   wydawaniem instrukcji, nie pamięcią).
4. Operacje delta net na GPU w jednym zgłoszeniu z GEMM: SSM_CONV (k=4) + SiLU, L2_NORM q/k, GATED_DELTA_NET
   (prefill: postać chunkowa WY/UT, C ≤ 64 w SLM; tg: krok rekurencji dla N sekwencji, stan w miejscu), gated RMSNorm.
5. IMROPE tekstu na GPU.
6. FA d256 GQA 4:1 z bramką wyjścia (attn_gen: nowy kształt; sprawdzić rejestry/NS).
7. ~~Enkoder FA d64×16~~ ZROBIONE K7 (b9ed855/f13b763): enkoder −13 %, NMSE 2e-13. Było: Enkoder (K5: FA d64×16 na CPU = 31 % enkodera, 0,65 s/zdjęcie): binarka FA d64 HKV 16 — tani krok (generator istnieje); dlaczego ROPE wizji / CPY F16 zostały odrzucone (lista z rozgrzewki).
8. Partie zdjęć — K8: CPU/GEN9 -np 4 zmierzone (25,0 s/zdj.), K9 = tg partią na GPU. Było: Partie zdjęć (-np 4/8, klient równoległy): kernel małych partii (M = N) czytający wagi skwantyzowane; stan delta net
   N sekwencji na GPU; porównanie z CPU tg w partiach (raz, do pliku).
9. Poziom ISA tylko dla pętli ograniczonych obliczeniami, które po 3–8 są blisko sufitu z modelu.

## Dziennik

- 2026-11-18: gp krok 1 (results/qwen35-vlm-gp-2026-11-18.txt, a6e06ec); kp baza 16 GB (bfa9ccb); plan Fable
  (docs/qwen35-gpu-plan.md, niezacommitowany); pętla przygotowana.
- 2026-11-18 23:56 K0: worktree qwen35-gpu (blas + backend), build z main, A/B new/old/new: teksty == A4 bajtowo,
  czas w szumie (132/150/149 s na 4 zdjęcia); baza A/B ustalona (results/qwen35-k0-kp-2026-11-18.txt, 6701419 na qwen35-gpu).
- 2026-11-19 00:07 K1: próg elementwise po tokenach (ew_tokens, 43acb1c na qwen35-gpu): 21 144 -> 136 podziałów bez
  obejścia, tg 6,9–8,1, czas w szumie; teksty inne niż A4, na 000724 zgubiony „odwrócony STOP” -> dodany zestaw jakości (2b).
- 2026-11-19 00:13 K2: profil (ff6f726): prefill 49 s/4 zdj. = hgemm 17,5 (650 GFLOPS, sufit) + dekwantyzacja 12,5
  (8,9 CPU — Q5_K bez ścieżki GPU) + CPU ops ~14 + execbuf 2,6 + inne GPU 3,5; następny K3: Q5_K na GPU.
- 2026-11-19 00:25 K3: Q5_K na GPU (1876cfe blas, 921e26b backend): prefill 50,2 -> 42,7/43,1 s (−14,5 %), teksty == K1_a;
  przewidywane 39–41 — luka: ~4 ms narzutu na dekwantyzację przy użyciu (728×).
- 2026-11-19 00:37 K4: tools/op_profile (d697932): tekst 300 tok. CPU 7,5–9,4 s / GEN9 5,9–6,2 s, operacje CPU poza GEMM
  0,8–1,3 s (GDN 0,3–0,7, conv 0,1–0,2, FA d256 0,06–0,11); enkoder obrazu ~4–5 s/zdjęcie do rozbicia (K5).
- 2026-11-19 00:40 K5: enkoder 1,4–3,0 s/zdjęcie na GEN9 (CPU 2,4–4,7), FA d64 CPU 31 % (0ead78f); przewidywanie 4–5 s chybione;
  luka ~3 s/zdjęcie w serwerze -> hipoteza przepakowania przy każdym llama_decode (K6).
- 2026-11-19 00:43 K6: hipoteza przepakowania na każde llama_decode obalona (820ecc5); bilans poprawiony (reszta 0,6–1,3 s/zdj.).
- 2026-11-19 00:56 K7: uwaga enkodera na GPU (attn_qwenvl_tokc, b9ed855 blas / f13b763 backend): enkoder −13 %, 224 GFLOPS,
  NMSE 2e-13; pułapka: nowa binarka attention wymaga wpisu w 4 miejscach (Makefile, CMake ATTN_TOKC, bins[], lib/gen_kernels.py).
- 2026-11-19 01:02 K8: model kerneli Q (79b72dc): prefill fused ~−1,2 s/zdj. drogo; tg partią na GPU z cache FP16 ~300 ms/krok
  dla N ≤ 16 bez nowego kernela. Referencja -np 4: CPU 27,7, GEN9 25,0 s/zdj. (nowy najlepszy, ~144/h).
- 2026-11-19 01:22 K9 (3a886c3): -np 8 tg CPU 27,1 s/zdj. (gorzej niż -np 4); tg GPU z cache FP16 = swap (nieważny,
  przerwany) -> kernel małych partii czytający Q4/Q5/Q6 warunkiem tg na GPU przy 16 GB z pulpitem.
- 2026-11-19 01:17 K10 (e551c26): model kernela małych partii — v2 FP32 357 ms/krok (za wolno), v3 FP16 SIMD16 ~180–200 ms;
  następny: mikrobenchmark v3 na kształtach Qwen3.5 (K11).
- 2026-11-19 01:32 K11 (d9f03b1): v3 FP16 0,67–1,00× v2 (przewidziane 1,21–1,28×, obalone — nie FPU); v2 dziś
  90–133 GFLOPS; RW 8 spill pod obecnym IGC; FREEZE 2× wolniej (wzorzec dostępu) -> K12 diagnostyka bez odczytu wag + OA.
- 2026-11-19 01:40 K12 (1b3a3d1): diagnostyka FREEZE zniekształcona przez IGC (spill / usunięta praca); aktywacje = 93 %
  bajtów, odczyt rozproszony ~46 GB/s -> v4 z aktywacjami [k][t] i odczytem blokowym (K13).
- 2026-11-19 01:50 K13 (b9c3f0c): skinny v4 (aktywacje [k][t], block_read8) 2,0–2,1× v2 przy 8 tokenach; ograniczony
  wydawaniem (~2 instr./wagę), krok 4B ~290 ms kernela -> projekcja ~19 tok/s przy N = 8 (CPU 12).
- 2026-11-19 01:57 K14 (2c4053e): v4 Q5_K (1,20× Q4) i Q6_K (1,30×, bloki 224 B) poprawne; projekcja kroku 4B ~324 ms
  kernela przy N ≤ 8 -> następny: integracja w bibliotece (K15).
