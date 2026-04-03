"""
main_jocuri.py
==============
Interfata principala pentru rezolvarea problemelor de Teoria Jocurilor.

    PAS 1 — Citire matricea jocului + verificare punct de echilibru pur
    PAS 2 — Rezolvare PLB (MAX) cu ASP + deducere PLA prin dualitate
    PAS 3 — Calculul valorii jocului V, strategiilor mixte x_opt, y_opt + verificare
"""

import teoria_jocurilor as tj
import numpy as np


print("=" * 60)
print("  TEORIA JOCURILOR — STRATEGII MIXTE")
print("=" * 60)

# =============================================================================
#  Citire matricea jocului
# =============================================================================

print("\n  Introduceti matricea jocului Q (m x n).")
m = int(input("  Numar de randuri  (strategii jucator A): "))
n = int(input("  Numar de coloane  (strategii jucator B): "))

print(f"\n  Introduceti cele {m} randuri ale matricei Q")
print(f"  (cate {n} valori pe rand, separate prin spatiu):")

Q = []
for i in range(m):
    while True:
        try:
            rand = list(map(float, input(f"  a{i+1}: ").strip().split()))
            if len(rand) != n:
                print(f"  [!] Trebuie exact {n} valori. Reincearca.")
                continue
            Q.append(rand)
            break
        except ValueError:
            print("  [!] Valori invalide. Reincearca.")

print(f"\n  Matricea Q introdusa ({m}x{n}):")
for i in range(m):
    print(f"    a{i+1}: {Q[i]}")

# =============================================================================
#  Rezolvare completa
# =============================================================================

rezultat = tj.rezolva_joc(Q)

# =============================================================================
#  Afisare rezultat final
# =============================================================================

print("\n" + "=" * 60)
print("  REZUMAT FINAL")
print("=" * 60)

if rezultat is not None and len(rezultat) == 3 and rezultat[1] is not None:
    # Joc cu strategii mixte
    V, x_opt, y_opt = rezultat
    if V is not None:
        print(f"\n  Valoarea jocului: V = {round(V, 6)}")
        print(f"\n  Strategia mixta optima A (MIN):")
        for i in range(len(x_opt)):
            print(f"    a{i+1} -> x{i+1} = {x_opt[i]}  ({round(x_opt[i]*100, 2)}%)")
        print(f"\n  Strategia mixta optima B (MAX):")
        for j in range(len(y_opt)):
            print(f"    b{j+1} -> y{j+1} = {y_opt[j]}  ({round(y_opt[j]*100, 2)}%)")
elif rezultat is not None:
    # Joc cu punct de echilibru pur
    V = rezultat[0] if isinstance(rezultat, tuple) else rezultat
    print(f"\n  Jocul are punct de echilibru pur.")
    print(f"  Valoarea jocului: V = {round(float(V), 6)}")