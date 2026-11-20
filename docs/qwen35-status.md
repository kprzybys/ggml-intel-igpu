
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

(Pętla zatrzymana 2026-11-19 ~08:00 na prośbę Karola, w czystym miejscu: wszystko zacommitowane, kp wolny, kpds działa.)

K16c (wznowienie): powtórka pomiaru N = 8 NA ZASILANIU SIECIOWYM (sprawdzić /sys/class/power_supply/A*/online = 1 i
taktowanie przed każdym przebiegiem), naprzemiennie 2 rundy: (a) qsmall: libggml-gen9-k16b.so, GEN9_CACHE_MB=5000;
(b) czysta baza CPU: ten sam .so, GEN9_QSMALL=0 GEN9_MIN_BATCH=16 (wtedy M = 8 nie idzie na GPU). NSEQ=8 op_profile
64 48 + N = 4 dla porównania. Przewidywanie: (a) ~800–1000 ms/krok, (b) ~1400 ms. Potem rozliczyć, czemu mm_q_small w
backendzie to ~535 ms/krok przy ~324 ms kerneli w bench (201 wywołań: czekanie po każdym, pakowanie At na hoście,
userptr Y) — kandydat: zgłaszać wywołania bez czekania (GEN9_MM_NOWAIT-podobnie) w obrębie podziału grafu.
Potem K17: e2e -np 8 (8 zdjęć) z llama_vlm_par.py.

Baza: najlepiej 4 naraz 25,0 s/zdjęcie (K8). Backend z mm_q_small: ~/gen9-wt-qwen35/base/libggml-gen9-k16b.so (e642fd2
backend + 345b741 blas, prefix ~/gen9-wt-qwen35/prefix).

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
- 2026-11-19 02:12 K15 (ae274c5 blas, 4395474 backend): gen9blas_mm_q_small w bibliotece — poprawne pod kcl dla Q4/Q5/Q6,
  M 1–8, narzut 0,15–0,25 ms/wywołanie; następny: backend MUL_MAT (K16).
- 2026-11-19 08:00 K16 (e642fd2 backend, 345b741 blas): mm_q_small w backendzie dla 3–8 tokenów, sumy kontrolne zgodne;
  fuzja FFN/QKV omija małe partie; przepakowanie Q6_K w pasmach. Czasy K16b nieważne (odłączone zasilanie) — K16c.
  Pętla zatrzymana na prośbę Karola.

## Uwaga przy scalaniu gałęzi `qwen35-gpu` biblioteki z `gen12` (2026-11-21)
Od gen9-gpu-blas 3282b48 (gałąź `gen12`) każde budowanie CMake sprawdza wygenerowany kod kerneli z przypiętymi SHA-256
(`lib/check_kernel_sha.py`, `lib/kernel_sha256.txt` dla tabel, `asm/attn_sha256.txt` dla binarek attention). Zmiany
kerneli z `qwen35-gpu` (345b741: `mm_q_small`, przepakowanie Q6_K) zmienią `kernels.c`, więc po scaleniu budowanie
zatrzyma się z „DIFFERENT kernels.c”. To zamierzone: po sprawdzeniu, że zmiana tabeli jest celowa (golden na GPU),
`cmake --build <dir> --target gen9blas_kernel_sha_update` i commit `lib/kernel_sha256.txt` razem ze scaleniem;
nowa binarka attention: `make -C asm attn-sha` i commit `asm/attn_sha256.txt` (to piąte miejsce do wpisu obok
Makefile, CMake ATTN_TOKC, bins[], lib/gen_kernels.py). Obejście tylko awaryjne: `-DGEN9BLAS_CHECK_KERNEL_SHA=OFF`.
Opis: gen9-gpu-blas `docs/build-knowhow.md` (wiersz „Generated kernel code”).
