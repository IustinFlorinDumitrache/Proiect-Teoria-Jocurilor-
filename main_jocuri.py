"""
main_jocuri.py
==============
Interfata principala pentru rezolvarea problemelor de Teoria Jocurilor.

    PAS 1 — Citire matricea jocului + verificare punct de echilibru pur
    PAS 2 — Rezolvare PLB (MAX) cu ASP + deducere PLA prin dualitate
    PAS 3 — Calculul valorii jocului V, strategiilor mixte x_opt, y_opt + verificare
"""

import teoria_jocurilor as tj
from teoria_jocurilor import fmt_frac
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

if rezultat is not None and rezultat[0] is not None:
    if not isinstance(rezultat[0], (int, float)):
        # Joc cu strategii mixte
        V, x_opt, y_opt = rezultat
        if V is not None:
            print("\n" + "=" * 60)
            print("  REZUMAT FINAL")
            print("=" * 60)
            print(f"\n  Valoarea jocului: V = {fmt_frac(V)}")
            print(f"\n  Strategia mixta optima A (MIN):")
            for i in range(len(x_opt)):
                print(f"    a{i+1} -> x{i+1} = {fmt_frac(x_opt[i])}  ({round(x_opt[i]*100, 2)}%)")
            print(f"\n  Strategia mixta optima B (MAX):")
            for j in range(len(y_opt)):
                print(f"    b{j+1} -> y{j+1} = {fmt_frac(y_opt[j])}  ({round(y_opt[j]*100, 2)}%)")
    else:
        # Joc cu punct de echilibru pur
        V = rezultat[0]
        print("\n" + "=" * 60)
        print("  REZUMAT FINAL")
        print("=" * 60)
        print(f"\n  Jocul are punct de echilibru pur.")
        print(f"  Valoarea jocului: V = {fmt_frac(float(V))}")