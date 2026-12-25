# Conv engine v2

Ista aritmetika i isti registri kao v1 (PYNQ skripte se ne mijenjaju), ali:
1. AXI portovi 128 bita (16 bajtova po taktu umjesto 1)
2. blok redova u URAM-u: ulaz se čita jednom i koristi za sve izlazne kanale,
   težine se čitaju jednom po bloku (duboki slojevi: tačno jednom)
3. jedna pipeline petlja (piksel x MAC) s II=1, requant svih 16 izlaza paralelno

Procjena: ~48 M taktova po slici (87 % iskorištenja MAC jedinica)
-> ~0,5 s na 100 MHz, ~0,25 s na 200 MHz (samo engine; v1 je bio ~60 s).

## Koraci
1. U postojećem HLS projektu (RupoLov) zamijeni conv_engine.cpp, conv_engine.h i tb_conv.cpp ovim fajlovima.
2. C Simulation (6/6 PASS) -> C Synthesis -> Export RTL.
   Provjeri u izvještaju: PIX_MAC Interval = 1, URAM ~32, BRAM manje od 288.
3. Vivado: otvori projekat -> Tools -> Report IP Status -> Upgrade Selected (conv_engine) ->
   Validate -> Generate Bitstream. Clock ostavi 100 MHz za prvi test.
4. Na ploču kopiraj novi conv.bit, conv.hwh i xconv_engine_hw.h, pa pokreni
   test_conv_on_board.py (slojevi) i run_model_on_board.py (cijeli model).
